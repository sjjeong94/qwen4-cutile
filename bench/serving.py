"""Speed of serving: what the prefix cache, the KV pool and the scheduler do for documents, chats and streams, compared
with bench/baseline_serving.json. One model load, about 2.5 minutes.

    systemd-run --user --scope -p MemoryMax=26G uv run python bench/serving.py [--check] [--save-baseline]
        [--only documents turns chats same beside]

Measures with the server's default settings, greedy (n-gram rows read beforehand, so that the disk does not count):
  ttft_doc_1, _2, _3  time to the first token of the first, the second and the third question about a document (means
                      over documents of 9,000, 14,000 and 20,000 tokens)
  ttft_docs           three documents of 9,000 tokens asked about in turns: the later questions
  ttft_chats          two chats of 18,000 tokens in turns, about 300 new tokens each time: the later turns
  ttft_same_4         4 requests with the same prompt of 800 tokens (n = 4): the last one's first token
  pause               2 streams while a prompt of 16,000 tokens is computed: the longest time without output of one
  pause_4k            the same with a prompt of 4,000 tokens, which is one step
  streams             tok/s of the 2 streams together during the prompts of 16,000 tokens
  ttft_beside         time to the first token of those prompts

The engine is used without the HTTP server. The outputs of the last five depend on the timing and are not compared.
Everything else is as in bench/run.py, options included. --only measures a part: the documents (ttft_doc), those in turns
(ttft_docs), the chats, the same prompt (ttft_same_4) or what runs beside a prompt (the last four).
"""

import hashlib
import json
import random
import threading
import time
from pathlib import Path

import numpy as np
from run import QUESTIONS, ROOT, TEXT_COMMIT, Bench, git, is_time, main

BASELINE = ROOT / "bench" / "baseline_serving.json"
FOLLOW_UPS = ["Which part of it would you test first, and why? Answer in three sentences.",
              "Name the most surprising detail in it.", "이 문서를 세 문장으로 요약해줘.",
              "Which of its statements depend on the hardware? Give two examples.", "What is missing in it?",
              "Explain its second half to a beginner, in three sentences.", "Suggest a better title for it."]
# (longer than a KV block: the prompts part within the document's last block, and end in another one)
HOW = ("\n\nAnswer from the text above only. If it does not say, write that it does not. Do not quote more than one sentence of "
       "it, do not repeat the question, and do not add a heading, a list or a closing remark. Use the language of the question, "
       "and keep names, numbers and code exactly as they are written in the text.")
NEXT, ANSWER = "<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think></think>"     # of a chat's turn


class Stream:
    """A request, and when its output came."""

    def __init__(self, engine, ids, max_tokens):
        from qwen4_cutile.engine.request import Request, SamplingParams
        self.tokens, self.times, self.error, self.done = [], [], None, threading.Event()
        self.more = threading.Condition()
        self.engine = engine
        self.request = Request(list(ids), SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True), self._put)
        self.start = time.perf_counter()
        engine.add_request(self.request)

    def _put(self, out):
        with self.more:
            if out.token_ids:
                self.tokens += out.token_ids
                self.times += [time.perf_counter()] * len(out.token_ids)
            self.error = self.error or out.error
            if out.finished:
                self.done.set()
            self.more.notify_all()

    def wait(self, n=None):
        """Until it has n tokens (None: until it ends). -> self"""
        with self.more:
            if not self.more.wait_for(lambda: self.done.is_set() or (n is not None and len(self.tokens) >= n), 120):
                raise TimeoutError("a request did not go on")
        if self.error:
            raise RuntimeError(self.error)
        return self

    def stop(self):
        self.engine.abort(self.request)
        self.done.wait(20)

    @property
    def ttft(self) -> float:
        return self.times[0] - self.start


class Serving(Bench):
    def __init__(self, model_dir, **config):
        super().__init__(model_dir, **{"prefix_cache_slots": self.default("prefix_cache_slots"), **config})
        files = [f for f in git("ls-tree", "-r", "--name-only", TEXT_COMMIT).split() if f.endswith((".py", ".md"))]
        self.text = self.encode("".join(git("show", f"{TEXT_COMMIT}:{f}") for f in files))      # 130,000 tokens
        self.rng = None                          # of each part, so that --only measures the same

    @staticmethod
    def default(name):
        from qwen4_cutile.engine.engine import EngineConfig
        return getattr(EngineConfig, name)

    def clear(self):
        """Empty the prefix cache."""
        call = getattr(self.engine, "call", lambda f: f())      # (older commits have no such method)
        while call(self.engine.prefix.evict_one):
            pass

    def cut(self, n: int) -> list[int]:
        """n tokens of the text from a random place."""
        at = self.rng.randrange(len(self.text) - n)
        self.read_rows(self.text[at : at + n])
        return self.text[at : at + n]

    def about(self, doc: list[int], question: str) -> list[int]:
        """The prompt with a document and a question about it."""
        head, tail = self.template.render([{"role": "user", "content": "\0"}], reasoning_effort="off").split("\0")
        return self.encode(head) + doc + self.encode("\n\n" + question + HOW + tail)

    def ask(self, ids, max_tokens=80) -> Stream:
        self.read_rows(ids[-1000:])
        return Stream(self.engine, ids, max_tokens).wait()

    # ---- measurements: [(name, value, single values, output tokens or None)]
    def documents(self):
        ttft, tokens = [[], [], []], [[], [], []]
        for n in (9000, 14000, 20000):
            self.clear()
            doc = self.cut(n)
            for k in range(3):
                s = self.ask(self.about(doc, FOLLOW_UPS[k]))
                ttft[k].append(s.ttft)
                tokens[k].append(s.tokens)
        return [(f"ttft_doc_{k + 1}", float(np.mean(ttft[k])), ttft[k], tokens[k]) for k in range(3)]

    def documents_in_turns(self):
        self.clear()
        docs, ttft, tokens = [self.cut(9000) for _ in range(3)], [], []
        for k in range(4):
            for doc in docs:
                s = self.ask(self.about(doc, FOLLOW_UPS[k]))
                if k:
                    ttft.append(s.ttft)
                tokens.append(s.tokens)
        return [("ttft_docs", float(np.mean(ttft)), ttft, tokens)]

    def chats(self):
        self.clear()
        chats, ttft, tokens = [self.about(self.cut(18000), FOLLOW_UPS[0]) for _ in range(2)], [], []
        for k in range(4):
            for i, ids in enumerate(chats):
                s = self.ask(ids, 100)
                if k:
                    ttft.append(s.ttft)
                tokens.append(s.tokens)
                chats[i] = (ids + s.tokens + self.encode(NEXT) + self.cut(150)
                            + self.encode("\n\n" + FOLLOW_UPS[k + 1] + ANSWER))
        return [("ttft_chats", float(np.mean(ttft)), ttft, tokens)]

    def same_prompt(self):
        ttft, tokens = [], []
        for _ in range(4):
            self.clear()
            ids = self.about(self.cut(780), FOLLOW_UPS[0])
            streams = [Stream(self.engine, ids, 8) for _ in range(4)]
            ttft.append(max(s.wait().ttft for s in streams))
        return [("ttft_same_4", float(np.median(ttft)), ttft, None)]

    def pauses(self, n: int, count: int) -> tuple[list, list, list]:
        """(longest pause, tok/s of the streams, time to the first token of the prompt) for each of `count` prompts of n
        tokens that come while two streams run."""
        pause, rate, ttft = [], [], []
        for k in range(count):
            self.clear()
            streams = [Stream(self.engine, self.chat(q), 4000) for q in QUESTIONS[2 * k : 2 * k + 2]]
            for s in streams:
                s.wait(60)
            prompt = Stream(self.engine, self.cut(n), 1).wait()
            end = prompt.times[0]
            for s in streams:
                s.wait(len(s.tokens) + 20)
                s.stop()
            gaps, got = [], 0
            for s in streams:
                t = np.array(s.times)
                near = t[(t >= prompt.start - 0.05) & (t <= end + 0.5)]     # (with the output before and after)
                gaps.append(float(np.diff(near).max()))
                got += int(((t >= prompt.start) & (t <= end)).sum())
            pause.append(max(gaps))
            rate.append(got / (end - prompt.start))
            ttft.append(prompt.ttft)
        return pause, rate, ttft

    def beside(self):
        self.pauses(4000, 1)                     # captures the graphs
        pause, rate, ttft = self.pauses(16000, 3)
        short, _, _ = self.pauses(4000, 3)
        return [("pause", float(np.median(pause)), pause, None), ("pause_4k", float(np.median(short)), short, None),
                ("streams", float(np.median(rate)), rate, None), ("ttft_beside", float(np.median(ttft)), ttft, None)]


PARTS = {"documents": Serving.documents, "turns": Serving.documents_in_turns, "chats": Serving.chats,
         "same": Serving.same_prompt, "beside": Serving.beside}


def measure(model_dir, only=PARTS, **config) -> dict:
    b = Serving(model_dir, **config)
    values, tokens, samples = {}, {}, {}
    try:
        b.rng = random.Random(0)
        for n in (600, 4096, 9000):              # compiles what the warm-up of the engine did not, see Bench.warm_up
            b.run([b.cut(n)], 2)
        for part in only:
            b.rng = random.Random(part)
            for name, value, single, out in PARTS[part](b):
                values[name], samples[name] = value, [round(float(x), 4) for x in single]
                if out is not None:
                    tokens[name] = hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16]
                print(f"  {name}: {value:.3f}" if is_time(name) else f"  {name}: {value:.1f}", samples[name], flush=True)
    finally:
        b.engine.shutdown()
    return {"values": values, "tokens": tokens, "samples": samples, "expert_slots": b.engine.model.experts.num_slots}


if __name__ == "__main__":
    main(__doc__, measure, BASELINE, "serving-", tuple(PARTS))
