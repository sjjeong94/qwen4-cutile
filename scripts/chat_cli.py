"""Interactive chat client for testing the server (standard library only).

Start the server first (`uv run qwen4-cutile`), then:

    uv run python scripts/chat_cli.py                          # interactive chat, thinking on
    uv run python scripts/chat_cli.py --no-think               # answer directly (no reasoning)
    uv run python scripts/chat_cli.py --prompt "Hello"         # one question, print the answer, exit
    echo "Describe it" | uv run python scripts/chat_cli.py --prompt - --image photo.jpg

Replies stream as they are generated; reasoning (inside <think>) is shown dimmed. After each reply a
stats line shows time to first token, decode speed, and prompt / cached / generated token counts.
Ctrl-C stops the current reply (the server aborts the request); Ctrl-D or /exit quits.

Commands in interactive mode:
    /help                 this list
    /reset                forget the conversation (keeps the system prompt)
    /system [text]        set (or clear) the system prompt; also resets the conversation
    /image <path>         attach an image (PNG or JPEG) to the next message
    /think on|off         reasoning mode (also switches the default sampling preset)
    /show on|off          show or hide reasoning text
    /set <key> <value>    temperature, top_p, top_k, presence_penalty, max_tokens or seed ("none" unsets)
    /params               current sampling parameters
    /history              the conversation so far
    /exit                 quit
A line ending with a backslash continues on the next line.
"""

import argparse
import base64
import json
import mimetypes
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import readline  # noqa: F401  (line editing and history for input())
except ImportError:
    pass

# Sampling presets recommended by the Qwen3.5 model card for general tasks.
PRESETS = {
    True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5},    # thinking
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},    # non-thinking
}
PARAM_TYPES = {"temperature": float, "top_p": float, "top_k": int, "presence_penalty": float,
               "max_tokens": int, "seed": int}


class Style:
    def __init__(self, enabled: bool):
        self.on = enabled

    def __call__(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.on else text

    def dim(self, t):
        return self("2", t)

    def bold(self, t):
        return self("1", t)

    def red(self, t):
        return self("31", t)

    def cyan(self, t):
        return self("36", t)


class Client:
    def __init__(self, url: str, timeout: float = 600):
        self.url = url.rstrip("/")
        self.timeout = timeout

    def get(self, path: str) -> dict:
        with urllib.request.urlopen(self.url + path, timeout=10) as r:
            return json.loads(r.read())

    def stream_chat(self, body: dict):
        """Yields parsed SSE chunks from /v1/chat/completions."""
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data: "):
                    continue
                data = line[6:]
                if data == b"[DONE]":
                    return
                yield json.loads(data)


def server_error(e: urllib.error.HTTPError) -> str:
    try:
        return json.loads(e.read()).get("error", {}).get("message") or str(e)
    except Exception:
        return str(e)


def image_part(path: str) -> dict:
    p = Path(path).expanduser()
    data = p.read_bytes()
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(data).decode()}"}}


class Chat:
    def __init__(self, client: Client, model: str, args, style: Style, out=sys.stdout):
        self.client, self.model, self.style, self.out = client, model, style, out
        self.think = not args.no_think
        self.show_thinking = not args.hide_thinking
        self.system = args.system
        self.overrides = {k: getattr(args, k) for k in PARAM_TYPES if getattr(args, k) is not None}
        self.messages: list[dict] = []
        self.pending_images: list[dict] = []
        self.show_stats = not args.no_stats

    # ---- state
    def params(self) -> dict:
        p = dict(PRESETS[self.think])
        p.update(self.overrides)
        return p

    def reset(self):
        self.messages = []
        self.pending_images = []

    def request_messages(self) -> list[dict]:
        sys_msg = [{"role": "system", "content": self.system}] if self.system else []
        return sys_msg + self.messages

    # ---- one turn
    def ask(self, text: str) -> bool:
        """Send a user message and stream the reply. Returns False on an error."""
        content = [*self.pending_images, {"type": "text", "text": text}] if self.pending_images else text
        self.messages.append({"role": "user", "content": content})
        self.pending_images = []
        body = {"model": self.model, "messages": self.request_messages(), "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": self.think}, **self.params()}
        w, s = self.out.write, self.style
        t0 = time.perf_counter()
        t_first = t_last = None
        answer, usage, finish, phase = [], {}, None, None
        try:
            for chunk in self.client.stream_chat(body):
                if "error" in chunk:
                    raise RuntimeError(chunk["error"].get("message", "server error"))
                if chunk.get("usage"):
                    usage = chunk["usage"]
                for ch in chunk.get("choices", []):
                    d = ch.get("delta", {})
                    finish = ch.get("finish_reason") or finish
                    r, c = d.get("reasoning_content"), d.get("content")
                    if not (r or c):
                        continue
                    t_last = time.perf_counter()
                    t_first = t_first or t_last
                    if r:
                        if phase != "reasoning":
                            phase = "reasoning"
                            w(s.dim("[thinking]\n" if self.show_thinking else "[thinking...]"))
                        if self.show_thinking:
                            w(s.dim(r))
                    if c:
                        if phase == "reasoning":
                            w(s.dim("\n[/thinking]\n\n") if self.show_thinking else s.dim(" done\n"))
                        phase = "content"
                        answer.append(c)
                        w(c)
                    self.out.flush()
        except KeyboardInterrupt:
            finish = "interrupted"
            w(s.red("\n[stopped]"))
        except urllib.error.HTTPError as e:
            w(s.red(f"\nerror {e.code}: {server_error(e)}\n"))
            self.messages.pop()
            return False
        except (urllib.error.URLError, ConnectionError, RuntimeError) as e:
            w(s.red(f"\nerror: {getattr(e, 'reason', e)}\n"))
            self.messages.pop()
            return False
        w("\n")
        self.messages.append({"role": "assistant", "content": "".join(answer)})
        if self.show_stats:
            self.print_stats(t0, t_first, t_last, usage, finish)
        return True

    def print_stats(self, t0, t_first, t_last, usage, finish):
        parts = []
        if t_first is not None:
            parts.append(f"TTFT {(t_first - t0) * 1e3:.0f} ms")
        n = usage.get("completion_tokens")
        if n and n > 1 and t_first is not None and t_last > t_first:
            parts.append(f"{(n - 1) / (t_last - t_first):.1f} tok/s")
        if usage:
            cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            parts.append(f"prompt {usage.get('prompt_tokens', 0)} (cached {cached}) / output {n or 0} tokens")
        if finish and finish != "stop":
            parts.append(f"finish: {finish}")
        self.out.write(self.style.dim("  " + " | ".join(parts)) + "\n")

    # ---- commands
    def command(self, line: str) -> bool:
        """Handle a /command. Returns False to quit."""
        cmd, _, arg = line[1:].partition(" ")
        arg = arg.strip()
        s, w = self.style, self.out.write
        if cmd in ("exit", "quit", "q"):
            return False
        if cmd == "help":
            w(__doc__[__doc__.index("Commands"):] + "\n")
        elif cmd == "reset":
            self.reset()
            w(s.dim("conversation cleared\n"))
        elif cmd == "system":
            self.system = arg or None
            self.reset()
            w(s.dim(f"system prompt {'set' if arg else 'cleared'}; conversation cleared\n"))
        elif cmd == "image":
            if not arg:
                w(s.red("usage: /image <path>\n"))
            else:
                try:
                    self.pending_images.append(image_part(arg))
                    w(s.dim(f"attached {arg} ({len(self.pending_images)} image(s) for the next message)\n"))
                except OSError as e:
                    w(s.red(f"cannot read {arg}: {e}\n"))
        elif cmd in ("think", "show"):
            if arg not in ("on", "off"):
                w(s.red(f"usage: /{cmd} on|off\n"))
            elif cmd == "think":
                self.think = arg == "on"
                w(s.dim(f"thinking {arg}; sampling: {self.params()}\n"))
            else:
                self.show_thinking = arg == "on"
                w(s.dim(f"reasoning text {'shown' if self.show_thinking else 'hidden'}\n"))
        elif cmd == "set":
            key, _, val = arg.partition(" ")
            if key not in PARAM_TYPES or not val:
                w(s.red(f"usage: /set <{'|'.join(PARAM_TYPES)}> <value|none>\n"))
            elif val.strip() == "none":
                self.overrides.pop(key, None)
                w(s.dim(f"{key} unset; sampling: {self.params()}\n"))
            else:
                try:
                    self.overrides[key] = PARAM_TYPES[key](val.strip())
                    w(s.dim(f"sampling: {self.params()}\n"))
                except ValueError:
                    w(s.red(f"{key} needs {'an integer' if PARAM_TYPES[key] is int else 'a number'}\n"))
        elif cmd == "params":
            w(s.dim(f"thinking {'on' if self.think else 'off'}; sampling: {self.params()}\n"))
        elif cmd == "history":
            for m in self.request_messages():
                c = m["content"]
                if isinstance(c, list):
                    n_img = sum(p["type"] == "image_url" for p in c)
                    c = f"[{n_img} image(s)] " + " ".join(p.get("text", "") for p in c if p["type"] == "text")
                w(f"{s.bold(m['role'])}: {c}\n")
        else:
            w(s.red(f"unknown command /{cmd} (try /help)\n"))
        return True


def read_message(style: Style) -> str | None:
    """One user message; a trailing backslash continues the line. None on EOF."""
    lines = []
    prompt = style.cyan(">>> ")
    while True:
        try:
            line = input(prompt)
        except EOFError:
            return None
        if line.endswith("\\"):
            lines.append(line[:-1])
            prompt = style.cyan("... ")
            continue
        lines.append(line)
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Chat with the serve OpenAI-compatible server.",
                                 epilog="Interactive commands: start the client and type /help.")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="server address")
    ap.add_argument("--model", help="model id (default: the server's first model)")
    ap.add_argument("--system", help="system prompt")
    ap.add_argument("--no-think", action="store_true", help="disable reasoning (enable_thinking=false)")
    ap.add_argument("--hide-thinking", action="store_true", help="do not print reasoning text")
    ap.add_argument("--no-stats", action="store_true", help="no stats line after replies")
    ap.add_argument("--no-color", action="store_true", help="plain output (default when not a terminal)")
    ap.add_argument("--prompt", help="ask one question and exit ('-' reads it from stdin)")
    ap.add_argument("--image", action="append", default=[], help="attach an image to the first message")
    for k, t in PARAM_TYPES.items():
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, type=t,
                        help="default: model card preset for the mode" if k != "max_tokens" and k != "seed"
                        else None)
    args = ap.parse_args()

    style = Style(sys.stdout.isatty() and not args.no_color)
    client = Client(args.url)
    try:
        health = client.get("/health")
        model = args.model or client.get("/v1/models")["data"][0]["id"]
    except (urllib.error.URLError, ConnectionError) as e:
        print(style.red(f"cannot reach the server at {args.url}: {getattr(e, 'reason', e)}"), file=sys.stderr)
        print("start it with: uv run python -m serve.server", file=sys.stderr)
        return 2

    chat = Chat(client, model, args, style)
    try:
        for path in args.image:
            chat.pending_images.append(image_part(path))
    except OSError as e:
        print(style.red(f"cannot read image: {e}"), file=sys.stderr)
        return 2

    if args.prompt is not None:   # one-shot
        text = sys.stdin.read() if args.prompt == "-" else args.prompt
        return 0 if chat.ask(text) else 1

    print(style.bold(f"{model}") + style.dim(f" at {args.url} (running {health.get('running', 0)}, "
                                              f"waiting {health.get('waiting', 0)})"))
    print(style.dim(f"thinking {'on' if chat.think else 'off'}; /help for commands, Ctrl-D to quit"))
    while True:
        line = read_message(style)
        if line is None:
            print()
            return 0
        if not line.strip():
            continue
        if line.startswith("/"):
            if not chat.command(line.strip()):
                return 0
            continue
        chat.ask(line)


if __name__ == "__main__":
    sys.exit(main())
