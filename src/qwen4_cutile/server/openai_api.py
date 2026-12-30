"""OpenAI-compatible API: /v1/models, /v1/chat/completions, /v1/completions, /health."""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from jinja2.exceptions import TemplateError

from qwen4_cutile.chat_template import ChatTemplate
from qwen4_cutile.engine.engine import Engine
from qwen4_cutile.engine.request import Output, Request, SamplingParams
from qwen4_cutile.model.mrope import Image, ImageSpan, place_images
from qwen4_cutile.server import images
from qwen4_cutile.server.http import HTTPError, HTTPRequest, Response, SSEStream

log = logging.getLogger("qwen4_cutile.api")

THINK_END = "</think>"
TOOL_START = "<tool_call>"


@dataclass(frozen=True)
class ChatFormat:
    """How a model family marks reasoning and tool calls in its output."""
    reason_end: str
    tool_start: str
    parse_tools: Callable[[str, dict], list[dict]]
    reason_start: str | None = None     # marker that opens reasoning at the start of the output
    prompt_reasoning: str = "<think>"   # a prompt ending in this has opened reasoning already


# ------------------------------------------------------------------ output parsing

def _held_prefix(text: str, marker: str) -> int:
    """Length of the longest suffix of text that is a proper prefix of marker."""
    for n in range(min(len(marker) - 1, len(text)), 0, -1):
        if text.endswith(marker[:n]):
            return n
    return 0


class ChatOutputParser:
    """Splits generated text into reasoning_content / content / tool calls, incrementally."""

    def __init__(self, reasoning: bool, tools: list[dict] | None, fmt: ChatFormat | None = None):
        self.fmt = fmt or QWEN
        self.phase = "reasoning" if reasoning else "content"
        self.tools = {t["function"]["name"]: t["function"] for t in (tools or []) if t.get("type") == "function"}
        self.buf = ""
        self.tool_buf = ""
        self.content_started = False
        self.reason_nl = reasoning

    def feed(self, text: str) -> list[dict]:
        self.buf += text
        out = []
        end, start, tool_start = self.fmt.reason_end, self.fmt.reason_start, self.fmt.tool_start
        while self.buf:
            if self.phase == "content" and start and not self.content_started:
                # the output may open with a reasoning block (Gemma: <|channel>thought\n...<channel|>)
                lead = self.buf.lstrip("\n")
                if lead.startswith(start):
                    self.buf = lead[len(start):]
                    self.phase = "reasoning"
                    self.reason_nl = True
                    continue
                if start.startswith(lead):   # could still become the marker
                    break
            if self.phase == "reasoning":
                if self.reason_nl:   # the newline after the opening marker
                    self.buf = self.buf.removeprefix("\n")
                    self.reason_nl = False
                    if not self.buf:
                        break
                k = self.buf.find(end)
                if k >= 0:
                    if k:
                        out.append({"reasoning_content": self.buf[:k]})
                    self.buf = self.buf[k + len(end):]
                    self.phase = "content"
                    continue
                hold = _held_prefix(self.buf, end)
                emit, self.buf = self.buf[: len(self.buf) - hold], self.buf[len(self.buf) - hold:]
                if emit:
                    out.append({"reasoning_content": emit})
                break
            if self.phase == "content":
                if not self.content_started:
                    self.buf = self.buf.lstrip("\n")
                    if not self.buf:
                        break
                k = self.buf.find(tool_start) if self.tools else -1
                if k >= 0:
                    self._content(out, self.buf[:k].rstrip("\n") if k else "")
                    self.tool_buf += self.buf[k:]
                    self.buf = ""
                    self.phase = "tools"
                    break
                hold = _held_prefix(self.buf, tool_start) if self.tools else 0
                emit = self.buf[: len(self.buf) - hold]
                if self.tools:  # trailing newlines may precede a tool call: release them later
                    emit = emit.rstrip("\n")
                self.buf = self.buf[len(emit):]
                self._content(out, emit)
                break
            # tools: collect everything until the end
            self.tool_buf += self.buf
            self.buf = ""
        return out

    def _content(self, out, text):
        if text:
            self.content_started = True
            out.append({"content": text})

    def finish(self) -> tuple[list[dict], list[dict]]:
        out = []
        if self.buf:
            key = "reasoning_content" if self.phase == "reasoning" else "content"
            out.append({key: self.buf})
            self.buf = ""
        calls = self.fmt.parse_tools(self.tool_buf, self.tools) if self.tool_buf else []
        if self.tool_buf and not calls:
            out.append({"content": self.tool_buf})
        return out, calls


_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNC_RE = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.S)


def parse_tool_calls(text: str, tools: dict) -> list[dict]:
    calls = []
    for body in _CALL_RE.findall(text):
        f = _FUNC_RE.search(body)
        if not f:
            continue
        name = f.group(1).strip()
        props = (tools.get(name, {}).get("parameters") or {}).get("properties", {})
        args = {}
        for pname, raw in _PARAM_RE.findall(f.group(2)):
            pname = pname.strip()
            val = raw[1:] if raw.startswith("\n") else raw
            val = val[:-1] if val.endswith("\n") else val
            ptype = (props.get(pname) or {}).get("type")
            if ptype != "string":
                try:
                    val = json.loads(val)
                except (json.JSONDecodeError, ValueError):
                    pass
            args[pname] = val
        calls.append(_call(name, args))
    return calls


def _call(name: str, args) -> dict:
    return {"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


QWEN = ChatFormat(reason_end=THINK_END, tool_start=TOOL_START, parse_tools=parse_tool_calls)


# ------------------------------------------------------------------ logprobs

def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's bytes_to_unicode (byte-level BPE token strings -> raw bytes)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class TokenText:
    """Token id -> (display string, raw bytes), cached."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.dec = _byte_decoder()
        self.cache: dict[int, tuple[str, list[int]]] = {}

    def __call__(self, tid: int) -> tuple[str, list[int]]:
        hit = self.cache.get(tid)
        if hit is None:
            piece = self.tok.id_to_token(tid) or ""
            raw = b"".join(bytes([self.dec[ch]]) if ch in self.dec else ch.encode() for ch in piece)
            hit = self.cache[tid] = (raw.decode("utf-8", errors="replace"), list(raw))
        return hit

    def completion_entries(self, lps, offset: int = 0) -> tuple[dict, int]:
        """Legacy completions format; returns (logprobs dict, next text offset)."""
        d = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
        for tid, lp, top in lps or []:
            t = self(tid)[0]
            d["tokens"].append(t)
            d["token_logprobs"].append(lp)
            d["top_logprobs"].append({self(i)[0]: v for i, v in top})
            d["text_offset"].append(offset)
            offset += len(t)
        return d, offset

    def chat_entries(self, lps) -> list[dict]:
        out = []
        for tid, lp, top in lps or []:
            t, b = self(tid)
            out.append({"token": t, "logprob": lp, "bytes": b, "top_logprobs": [
                {"token": self(i)[0], "logprob": v, "bytes": self(i)[1]} for i, v in top]})
        return out


# ------------------------------------------------------------------ request helpers

def _num(body, key, default, lo=None, hi=None, typ=float):
    v = body.get(key)
    if v is None:
        return default
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise HTTPError(400, f"'{key}' must be a number")
    v = typ(v)
    if (lo is not None and v < lo) or (hi is not None and v > hi):
        raise HTTPError(400, f"'{key}' must be in [{lo}, {hi}]")
    return v


SAMPLING_KEYS = ("temperature", "top_p", "top_k")


def generation_defaults(model_dir) -> dict:
    """The model's recommended sampling (generation_config.json: temperature, top_p, top_k), used for
    what a request leaves out. Empty if the file is missing or says do_sample: false."""
    f = Path(model_dir) / "generation_config.json"
    if not f.exists():
        return {}
    conf = json.loads(f.read_text(encoding="utf-8"))
    if conf.get("do_sample") is False:
        return {}
    return {k: conf[k] for k in SAMPLING_KEYS
            if isinstance(conf.get(k), (int, float)) and not isinstance(conf.get(k), bool)}


def sampling_params(body: dict, prompt_len: int, max_model_len: int, logprobs: int | None = None,
                    limit_note: str = "", defaults: dict | None = None) -> SamplingParams:
    """defaults: sampling values for keys the request leaves out (generation_defaults)."""
    d = defaults or {}
    if prompt_len >= max_model_len:
        raise HTTPError(400, f"prompt is {prompt_len} tokens; maximum context length is {max_model_len}"
                        f"{limit_note}", code="context_length_exceeded")
    room = max_model_len - prompt_len
    max_tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    if max_tokens is None:
        max_tokens = room
    elif not isinstance(max_tokens, int) or max_tokens < 1:
        raise HTTPError(400, "'max_tokens' must be a positive integer")
    elif max_tokens > room:
        raise HTTPError(400, f"prompt ({prompt_len}) + max_tokens ({max_tokens}) exceeds the maximum "
                        f"context length {max_model_len}{limit_note}", code="context_length_exceeded")
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop) or len(stop) > 16:
        raise HTTPError(400, "'stop' must be a string or a list of up to 16 strings")
    seed = body.get("seed")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise HTTPError(400, "'seed' must be an integer")
    return SamplingParams(
        max_tokens=max_tokens,
        temperature=_num(body, "temperature", float(d.get("temperature", 1.0)), 0.0, 2.0),
        top_p=_num(body, "top_p", float(d.get("top_p", 1.0)), 0.0, 1.0) or 1e-6,
        top_k=_num(body, "top_k", int(d.get("top_k", 0)), -1, None, int),
        presence_penalty=_num(body, "presence_penalty", 0.0, -2.0, 2.0),
        frequency_penalty=_num(body, "frequency_penalty", 0.0, -2.0, 2.0),
        seed=seed,
        stop=stop,
        stop_token_ids=[int(t) for t in body.get("stop_token_ids") or []],
        ignore_eos=bool(body.get("ignore_eos", False)),
        logprobs=logprobs,
    )


def _content(content, role, urls: list[str]):
    """Message content -> a string (text parts are joined), or the list of its parts if there are images, whose URLs go to
    urls."""
    if content is None or isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise HTTPError(400, "message content must be a string or a list of parts")
    parts, before = [], len(urls)
    for p in content:
        kind = p.get("type") if isinstance(p, dict) else None
        if isinstance(p, str):
            parts.append(p)
        elif kind == "text":
            parts.append(p.get("text", ""))
        elif kind == "image_url" and role in ("user", "tool"):
            url = p.get("image_url")
            url = url.get("url") if isinstance(url, dict) else url
            if not isinstance(url, str):
                raise HTTPError(400, "'image_url' must be an object with a 'url'")
            urls.append(url)
            parts.append({"type": "image"})
        else:
            raise HTTPError(400, f"unsupported content part type {kind or p!r} in {role} message "
                            "(text is supported, and image_url in user and tool messages)")
    if len(urls) == before:
        return "".join(parts)
    return [{"type": "text", "text": p} if isinstance(p, str) else p for p in parts]


def normalize_messages(messages) -> tuple[list[dict], list[str]]:
    """Validate chat messages. -> the messages, and the URLs of their images in the order of the prompt"""
    if not isinstance(messages, list) or not messages:
        raise HTTPError(400, "'messages' must be a non-empty list")
    out, urls = [], []
    for m in messages:
        if not isinstance(m, dict) or "role" not in m:
            raise HTTPError(400, "each message must be an object with a 'role'")
        m = dict(m)
        role = m["role"]
        if role == "developer":
            m["role"] = role = "system"
        if role not in ("system", "user", "assistant", "tool"):
            raise HTTPError(400, f"unsupported role {role!r}")
        m["content"] = _content(m.get("content"), role, urls) or ""
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = dict(c.get("function", {}))
                if isinstance(fn.get("arguments"), str):
                    try:
                        fn["arguments"] = json.loads(fn["arguments"] or "{}")
                    except json.JSONDecodeError:
                        raise HTTPError(400, "tool_calls[].function.arguments must be valid JSON") from None
                calls.append({**c, "function": fn})
            m["tool_calls"] = calls
        out.append(m)
    return out, urls


# ------------------------------------------------------------------ API

def _logged(put, rid: str, index: int | None):
    """Wrap a request callback to log a summary (tokens, TTFT, throughput) when the request finishes.
    Runs on the engine thread."""
    t0 = time.monotonic()
    ttft = None

    def cb(out: Output):
        nonlocal ttft
        now = time.monotonic()
        if ttft is None and out.token_ids:
            ttft = now - t0
        if out.finished:
            e2e = now - t0
            gen = e2e - (ttft or e2e)
            rate = (out.completion_tokens - 1) / gen if out.completion_tokens > 1 and gen > 0 else 0.0
            tag = rid if index is None else f"{rid}[{index}]"
            fn = log.warning if out.finish_reason in ("error", "abort") else log.info
            fn("%s %-6s | in %6d (cached %6d) | out %5d | %5.1f tok/s | first token %s | total %6.2f s%s",
               tag, out.finish_reason, out.prompt_tokens, out.cached_tokens, out.completion_tokens, rate,
               f"{ttft:5.2f} s" if ttft is not None else "      -", e2e, f" | {out.error}" if out.error else "")
        put(out)
    return cb


class OpenAIAPI:
    def __init__(self, engine: Engine, model_name: str, chat_template: ChatTemplate,
                 sampling_defaults: dict | None = None):
        """sampling_defaults: temperature / top_p / top_k for requests that leave them out."""
        self.engine = engine
        self.sampling_defaults = dict(sampling_defaults or {})
        self.model_name = model_name
        self.template = chat_template
        self.created = int(time.time())
        self.token_text = TokenText(engine.tokenizer)
        self.fmt = QWEN
        # one at a time: a large image takes some hundred MB while it is decoded
        self.decoder = ThreadPoolExecutor(1, thread_name_prefix="images")
        self.recent = images.RecentImages()             # (used on that thread only)

    def routes(self):
        return {
            ("GET", "/health"): self.health,
            ("GET", "/v1/models"): self.models,
            ("POST", "/v1/chat/completions"): self.chat,
            ("POST", "/v1/completions"): self.completions,
        }

    async def health(self, req: HTTPRequest):
        e = self.engine
        return Response.json({"status": "ok", "running": len(e.running), "waiting": len(e.waiting), **e.stats})

    def _limit_note(self) -> str:
        e = self.engine
        requested = getattr(e, "requested_max_model_len", e.config.max_model_len)
        if e.config.max_model_len < requested:
            return " (capped by the KV cache size; the server log suggests flags for more room)"
        return ""

    async def models(self, req: HTTPRequest):
        return Response.json({"object": "list", "data": [{
            "id": self.model_name, "object": "model", "created": self.created, "owned_by": "qwen4-cutile",
            "max_model_len": self.engine.config.max_model_len}]})

    # -- generation plumbing --------------------------------------------------

    async def _images(self, urls: list[str]) -> list[tuple[Image, int, int]]:
        """[(image, rows, columns of its tokens)]"""
        c = self.engine.config
        if urls and not c.vision:
            raise HTTPError(400, "this server takes no images (it was started without the vision encoder)")
        out, tokens = [], 0
        for url in urls:
            try:
                im = await asyncio.get_running_loop().run_in_executor(
                    self.decoder, self.recent.get, url, c.max_image_tokens)
            except ValueError as e:
                raise HTTPError(400, f"image {len(out) + 1}: {e}") from None
            rows, cols = (n // images.UNIT for n in im.shape[:2])
            out.append((im, rows, cols))
            tokens += rows * cols
            if tokens >= c.max_model_len:       # before the rest is decoded
                raise HTTPError(400, f"the first {len(out)} of {len(urls)} images are {tokens} tokens; maximum context length is "
                                f"{c.max_model_len}{self._limit_note()}", code="context_length_exceeded")
        return out

    def _submit(self, prompt_ids, params, n, rid="", stream=False, spans: list[ImageSpan] = ()):
        """Start n requests (spans: the images in the prompt); returns (queue of (index, Output), requests)."""
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        reqs = []
        for i in range(n):
            p = params
            if n > 1 and params.seed is not None:
                p = SamplingParams(**{**params.__dict__, "seed": params.seed + i})
            put = (lambda out, i=i: loop.call_soon_threadsafe(q.put_nowait, (i, out)))
            reqs.append(Request(list(prompt_ids), p, _logged(put, rid, i if n > 1 else None),
                                images=list(spans)))
        e = self.engine
        log.info("%s %-6s | in %6d | max out %d | temperature %g, top_p %g%s%s | %d running, %d waiting",
                 rid, "start", len(prompt_ids), params.max_tokens,
                 params.temperature, params.top_p, f", n={n}" if n > 1 else "",
                 (", stream" if stream else "") + (f", images: {len(spans)}" if spans else ""),
                 len(e.running), len(e.waiting))
        for r in reqs:
            self.engine.add_request(r)
        return q, reqs

    def _abort(self, reqs):
        for r in reqs:
            self.engine.abort(r)

    @staticmethod
    def _n(body):
        n = body.get("n", 1)
        if not isinstance(n, int) or not 1 <= n <= 16:
            raise HTTPError(400, "'n' must be an integer in [1, 16]")
        return n

    @staticmethod
    def _usage(prompt_tokens, completion_tokens, cached_tokens=0):
        return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens}}

    # -- chat ---------------------------------------------------------------

    async def chat(self, req: HTTPRequest):
        body = req.json()
        messages, urls = normalize_messages(body.get("messages"))
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
            tools = None
        kwargs = dict(body.get("chat_template_kwargs") or {})
        if body.get("reasoning_effort") is not None:   # OpenAI's field; Qwen4's template reads it
            kwargs.setdefault("reasoning_effort", body["reasoning_effort"])
        try:
            prompt = self.template.render(messages, tools=tools, add_generation_prompt=True, **kwargs)
        except TemplateError as e:
            raise HTTPError(400, f"chat template error: {e}") from None
        prompt_ids, spans = self.engine.tokenizer.encode(prompt, add_special_tokens=False).ids, []
        pad = self.engine.model_cfg.image_token_id
        if pad is not None:
            if prompt_ids.count(pad) != len(urls):      # (it would stand for an image, or take the place of one)
                raise HTTPError(400, f"the text of a message must not contain {self.engine.tokenizer.id_to_token(pad)}")
            prompt_ids, spans = place_images(prompt_ids, pad, await self._images(urls))
        elif urls:
            raise HTTPError(400, "this model takes no images")
        want_lp = bool(body.get("logprobs"))
        top = body.get("top_logprobs")
        if top is not None and (not isinstance(top, int) or not 0 <= top <= 20):
            raise HTTPError(400, "'top_logprobs' must be an integer in [0, 20]")
        if top and not want_lp:
            raise HTTPError(400, "'top_logprobs' requires 'logprobs': true")
        params = sampling_params(body, len(prompt_ids), self.engine.config.max_model_len,
                                 logprobs=(top or 0) if want_lp else None, limit_note=self._limit_note(),
                                 defaults=self.sampling_defaults)
        n = self._n(body)
        reasoning = prompt.rstrip("\n").endswith(self.fmt.prompt_reasoning)
        rid = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        q, reqs = self._submit(prompt_ids, params, n, rid[9:17], bool(body.get("stream")), spans)
        parsers = [ChatOutputParser(reasoning, tools, self.fmt) for _ in range(n)]
        base = {"id": rid, "created": created, "model": self.model_name}

        if body.get("stream"):
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

            async def produce(sse: SSEStream):
                chunk = lambda choices, **kw: {**base, "object": "chat.completion.chunk", "choices": choices, **kw}
                for i in range(n):
                    await sse.send(chunk([{"index": i, "delta": {"role": "assistant", "content": ""},
                                           "finish_reason": None}]))
                done, completion, cached = 0, 0, 0
                while done < n:
                    i, out = await q.get()
                    if out.error:
                        await sse.send({"error": {"message": out.error, "type": "server_error"}})
                        self._abort(reqs)
                        break
                    deltas = parsers[i].feed(out.text)
                    calls = []
                    if out.finished:
                        tail, calls = parsers[i].finish()
                        deltas += tail
                    lp = {"content": self.token_text.chat_entries(out.logprobs)} if out.logprobs else None
                    if lp and not deltas:
                        deltas = [{}]
                    for d in deltas:
                        ch = {"index": i, "delta": d, "finish_reason": None}
                        if lp:
                            ch["logprobs"], lp = lp, None
                        await sse.send(chunk([ch]))
                    if calls:
                        await sse.send(chunk([{"index": i, "delta": {"tool_calls": [
                            {"index": j, **c} for j, c in enumerate(calls)]}, "finish_reason": None}]))
                    if out.finished:
                        done += 1
                        completion += out.completion_tokens
                        cached = out.cached_tokens
                        reason = "tool_calls" if calls else out.finish_reason
                        await sse.send(chunk([{"index": i, "delta": {}, "finish_reason": reason}]))
                if include_usage:
                    await sse.send(chunk([], usage=self._usage(len(prompt_ids), completion, cached)))
                await sse.send("[DONE]")

            return SSEStream(produce, on_disconnect=lambda: self._abort(reqs))

        texts = [[] for _ in range(n)]
        lps = [[] for _ in range(n)]
        finals: list[Output | None] = [None] * n
        try:
            while not all(finals):
                i, out = await q.get()
                if out.error:
                    raise HTTPError(500, out.error, "server_error")
                texts[i].append(out.text)
                lps[i] += out.logprobs or []
                if out.finished:
                    finals[i] = out
        except (asyncio.CancelledError, HTTPError):      # the client has gone, or one of them failed
            self._abort(reqs)
            raise
        choices = []
        for i in range(n):
            p = parsers[i]
            deltas = p.feed("".join(texts[i]))
            tail, calls = p.finish()
            msg = {"role": "assistant", "content": "".join(d.get("content", "") for d in deltas + tail) or None}
            reasoning_text = "".join(d.get("reasoning_content", "") for d in deltas + tail)
            if reasoning_text:
                msg["reasoning_content"] = reasoning_text
            if calls:
                msg["tool_calls"] = calls
            elif msg["content"] is None:
                msg["content"] = ""
            logprobs = {"content": self.token_text.chat_entries(lps[i]), "refusal": None} if want_lp else None
            choices.append({"index": i, "message": msg, "logprobs": logprobs,
                            "finish_reason": "tool_calls" if calls else finals[i].finish_reason})
        completion = sum(f.completion_tokens for f in finals)
        return Response.json({**base, "object": "chat.completion", "choices": choices,
                              "usage": self._usage(len(prompt_ids), completion, finals[0].cached_tokens)})

    # -- completions ----------------------------------------------------------

    async def completions(self, req: HTTPRequest):
        body = req.json()
        prompt = body.get("prompt")
        if isinstance(prompt, list) and prompt and all(isinstance(t, int) for t in prompt):
            prompt_ids = prompt
        elif isinstance(prompt, list) and len(prompt) == 1 and isinstance(prompt[0], str):
            prompt_ids = self.engine.tokenizer.encode(prompt[0], add_special_tokens=False).ids
        elif isinstance(prompt, str):
            prompt_ids = self.engine.tokenizer.encode(prompt, add_special_tokens=False).ids
        else:
            raise HTTPError(400, "'prompt' must be a string or a list of token ids")
        if not prompt_ids:
            raise HTTPError(400, "'prompt' is empty")
        k = body.get("logprobs")
        if k is not None and (isinstance(k, bool) or not isinstance(k, int) or not 0 <= k <= 20):
            raise HTTPError(400, "'logprobs' must be an integer in [0, 20]")
        params = sampling_params(body, len(prompt_ids), self.engine.config.max_model_len, logprobs=k,
                                 limit_note=self._limit_note(), defaults=self.sampling_defaults)
        n = self._n(body)
        rid = f"cmpl-{uuid.uuid4().hex}"
        base = {"id": rid, "object": "text_completion", "created": int(time.time()), "model": self.model_name}
        q, reqs = self._submit(prompt_ids, params, n, rid=rid[5:13], stream=bool(body.get("stream")))

        if body.get("stream"):
            include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

            async def produce(sse: SSEStream):
                done, completion, cached = 0, 0, 0
                offsets = [0] * n
                while done < n:
                    i, out = await q.get()
                    if out.error:
                        await sse.send({"error": {"message": out.error, "type": "server_error"}})
                        self._abort(reqs)
                        break
                    lp = None
                    if k is not None and out.logprobs:
                        lp, offsets[i] = self.token_text.completion_entries(out.logprobs, offsets[i])
                    if out.text or out.finished or lp:
                        await sse.send({**base, "choices": [{"index": i, "text": out.text, "logprobs": lp,
                                                             "finish_reason": out.finish_reason}]})
                    if out.finished:
                        done += 1
                        completion += out.completion_tokens
                        cached = out.cached_tokens
                if include_usage:
                    await sse.send({**base, "choices": [], "usage": self._usage(len(prompt_ids), completion, cached)})
                await sse.send("[DONE]")

            return SSEStream(produce, on_disconnect=lambda: self._abort(reqs))

        texts = [[] for _ in range(n)]
        lps = [[] for _ in range(n)]
        finals: list[Output | None] = [None] * n
        try:
            while not all(finals):
                i, out = await q.get()
                if out.error:
                    raise HTTPError(500, out.error, "server_error")
                texts[i].append(out.text)
                lps[i] += out.logprobs or []
                if out.finished:
                    finals[i] = out
        except (asyncio.CancelledError, HTTPError):      # the client has gone, or one of them failed
            self._abort(reqs)
            raise
        choices = [{"index": i, "text": "".join(texts[i]),
                    "logprobs": self.token_text.completion_entries(lps[i])[0] if k is not None else None,
                    "finish_reason": finals[i].finish_reason} for i in range(n)]
        return Response.json({**base, "choices": choices,
                              "usage": self._usage(len(prompt_ids), sum(f.completion_tokens for f in finals),
                                                   finals[0].cached_tokens)})
