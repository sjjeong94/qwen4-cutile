"""Speed of the engine on fixed prompts, compared with bench/baseline.json. One model load, about 1.5 minutes.

    systemd-run --user --scope -p MemoryMax=26G uv run python bench/run.py [--check] [--save-baseline]

Measures, greedy unless noted:
  ttft_N      time to the first token of N-token prompts (no prefix cache; n-gram rows read beforehand, so
              that the disk does not count)
  decode      one request with MTP, prompts new to the expert cache
  sampled     the same at temperature 1.0, top-p 0.95, top-k 20, with a seed
  requests_8  8 requests at once, prefill included
  requests_2  2 requests at once with MTP, decode only

Prompts and their order are fixed, so the expert cache goes through the same states on every run. Results
go to bench/results/<commit>.json. --check: exit with status 1 if a speed is more than 10% (--tolerance) below
the baseline, or if output tokens changed. Changed tokens are a bug unless the change was meant to
alter the arithmetic. The baseline is of the machine named in it; make your own with --save-baseline.
--set gpu_memory_utilization=0.9 makes the number of expert slots, and with it the speed, independent of what other
programs take of the GPU's memory (as long as it is less than the rest), to compare two versions.

To measure an older commit with this script:
    git worktree add /tmp/old <commit>
    PYTHONPATH=/tmp/old/src uv run python bench/run.py --tag old
"""

import argparse
import ast
import hashlib
import json
import random
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "bench" / "baseline.json"
# Long prompts are cut from these files as they were at this commit: editing the repository must not
# change the benchmark.
TEXT_COMMIT = "4e85ec2"
TEXTS = [["src/qwen4_cutile/engine/engine.py", "src/qwen4_cutile/server/openai_api.py"],
         ["docs/optimizations.md", "README.md"],
         ["src/qwen4_cutile/kernels/gdn.py", "src/qwen4_cutile/kernels/attention.py"]]
LENGTHS = [(128, 6), (512, 6), (1024, 6), (2048, 3), (8188, 3)]     # (tokens, prompts)
QUESTIONS = [
    "Explain how a GPU executes a matrix multiplication, in detail.", "한국의 경제 발전 과정을 자세히 설명해줘.",
    "Write a red-black tree in Rust with insert and delete.", "Write a short story about a lighthouse keeper.",
    "Prove that there are infinitely many primes, then discuss their density.", "부산 3박 4일 여행 일정을 짜줘.",
    "Explain how TCP congestion control works.", "김치찌개 만드는 법을 알려줘.", "Write a Python LRU cache with tests.",
    "Compare Kant and Hume on causality.", "Solve x^3 - 6x^2 + 11x - 6 = 0 step by step.",
    "Describe the water cycle for children."]


def git(*args) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


class Bench:
    def __init__(self, model_dir, **config):
        """config: of the engine (default: no prefix cache)."""
        from qwen4_cutile.chat_template import ChatTemplate
        from qwen4_cutile.engine.engine import Engine, EngineConfig
        from qwen4_cutile.model.registry import tokenizer_dir
        self.engine = Engine(EngineConfig(model_dir, **{"prefix_cache_slots": 0, **config}))
        self.engine.start()
        self.samples = {}                        # the single times behind each median
        self.template = ChatTemplate.from_file(tokenizer_dir(model_dir))

    def encode(self, text):
        return self.engine.tokenizer.encode(text, add_special_tokens=False).ids

    def chat(self, question):
        return self.encode(self.template.render([{"role": "user", "content": question}], reasoning_effort="off"))

    def run(self, prompts, max_tokens, **sampling):
        """Run the prompts at once: ([tokens] per prompt, seconds to the first token of any, seconds in all)."""
        from qwen4_cutile.engine.request import Request, SamplingParams
        out, done, first = [[] for _ in prompts], [threading.Event() for _ in prompts], []
        errors = []

        def callback(j):
            def cb(o):
                if not first:
                    first.append(time.perf_counter())
                out[j].extend(o.token_ids)
                if o.error:
                    errors.append(o.error)
                if o.finished:
                    done[j].set()
            return cb
        params = {"temperature": 0.0, "max_tokens": max_tokens, "ignore_eos": True, **sampling}
        t = time.perf_counter()
        for j, ids in enumerate(prompts):
            self.engine.add_request(Request(ids, SamplingParams(**params), callback(j)))
        for d in done:
            if not d.wait(120):
                raise TimeoutError("a request did not finish")
        end = time.perf_counter()
        if errors:
            raise RuntimeError(errors[0])
        return out, first[0] - t, end - t

    def read_rows(self, ids):
        """Get the prompt's n-gram rows into the page cache."""
        m = self.engine.model
        for i in m.cfg.ple_layers:
            P = m.w.layers[i]["ple"]
            hist = np.concatenate([np.full(m.cfg.ngram_size - 1, m.cfg.eos_token_id), np.asarray(ids)])
            m._ngram_rows(P, m._ngram_ids(P, hist))

    # ---- measurements: (value, output tokens)
    def warm_up(self, texts):
        # Compiles the kernels of each size. New code compiles them at first use (2 s at 8K tokens), later
        # runs load them from cuTile's disk cache.
        for n, _ in LENGTHS:
            self.run([max(texts, key=len)[:n]], 2)
        for q in ("Count from 1 to 50.", "Tell me a joke.", "Name ten animals."):    # captures the graphs
            self.run([self.chat(q)], 60)

    def ttft(self, texts, n, count, rng):
        texts = [t for t in texts if len(t) > n]
        times, tokens = [], []
        for k in range(count):
            t = texts[k % len(texts)]
            start = rng.randrange(len(t) - n)
            ids = t[start : start + n]
            self.read_rows(ids)
            out, first, _ = self.run([ids], 1)
            times.append(first)
            tokens += out
        self.samples[f"ttft_{n}"] = [round(t, 4) for t in times]
        return float(np.median(times)), tokens

    def decode(self, questions, max_tokens, **sampling):
        n = seconds = 0
        tokens = []
        for q in questions:
            out, first, total = self.run([self.chat(q)], max_tokens, **sampling)
            n, seconds, tokens = n + len(out[0]) - 1, seconds + total - first, tokens + out
        return n / seconds, tokens

    def requests_8(self):
        prompts = [self.chat(q) for q in QUESTIONS[:8]]
        speeds, tokens = [], []
        for _ in range(3):                       # the first captures the graph for 8 requests
            out, _, total = self.run(prompts, 80)
            speeds.append(sum(map(len, out)) / total)
            tokens += out
        return float(np.median(speeds[1:])), tokens

    def requests_2(self):
        for _ in range(2):                       # captures the graphs: one per number of tokens in a step
            self.run([self.chat(q) for q in ("Count from 1 to 50.", "Tell me a joke.")], 60)
        n = seconds = 0
        tokens = []
        for i in range(0, len(QUESTIONS), 2):
            out, first, total = self.run([self.chat(q) for q in QUESTIONS[i : i + 2]], 120)
            n, seconds, tokens = n + sum(map(len, out)) - 2, seconds + total - first, tokens + out
        return n / seconds, tokens


def measure(model_dir, **config) -> dict:
    b = Bench(model_dir, **config)
    values, tokens = {}, {}

    def add(name, result):
        values[name], out = result
        tokens[name] = hashlib.sha256(json.dumps(out).encode()).hexdigest()[:16]
        print(f"  {name}: {values[name]:.3f}" if is_time(name) else f"  {name}: {values[name]:.1f}", flush=True)
    try:
        texts = [b.encode("".join(git("show", f"{TEXT_COMMIT}:{f}") for f in files)) for files in TEXTS]
        b.warm_up(texts)
        rng = random.Random(0)
        add("decode", b.decode(QUESTIONS, 120))
        add("sampled", b.decode(QUESTIONS[:6], 120, temperature=1.0, top_p=0.95, top_k=20, seed=1))
        for n, count in LENGTHS:
            add(f"ttft_{n}", b.ttft(texts, n, count, rng))
        add("requests_8", b.requests_8())
        add("requests_2", b.requests_2())
    finally:
        b.engine.shutdown()
    return {"values": values, "tokens": tokens, "samples": b.samples,
            "expert_slots": b.engine.model.experts.num_slots}


def is_time(name: str) -> bool:
    """Is this measurement a time in s (else: tok/s)?"""
    return name.startswith(("ttft", "pause"))


def compare(base: dict, new: dict, tolerance: float) -> tuple[list[str], list[str]]:
    """(table lines, problems). Speedup > 1 is faster, for times (s) and rates (tok/s) alike. A measurement without
    tokens is one whose output depends on the timing."""
    lines, problems = [f"{'':16s} {'baseline':>9s} {'now':>9s}  speedup  tokens"], []
    for name, v in new["values"].items():
        old = base["values"].get(name)
        if old is None:
            lines.append(f"{name:16s} {'-':>9s} {v:9.3f}")
            continue
        unit = "s" if is_time(name) else "tok/s"
        speedup = old / v if unit == "s" else v / old
        same = base["tokens"].get(name) == new["tokens"].get(name)
        shown = "-" if name not in new["tokens"] else "same" if same else "CHANGED"
        lines.append(f"{name:16s} {old:9.3f} {v:9.3f}  {speedup:6.2f}x  {shown:7s}   ({unit})")
        if speedup < 1 - tolerance:
            problems.append(f"{name} is {(1 - speedup) * 100:.0f}% slower")
        if not same:
            problems.append(f"{name}: output tokens changed")
    problems += [f"{name} was not measured" for name in base["values"] if name not in new["values"]]
    return lines, problems


def main(doc=__doc__, measure=measure, baseline=BASELINE, prefix="", parts=()):
    """prefix: of the results file. parts: names that --only may give to `measure`."""
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "models" / "Qwen4-35B-A3B"))
    p.add_argument("--tag", help="name of the results file (default: the commit)")
    p.add_argument("--check", action="store_true", help="exit with status 1 on a regression")
    p.add_argument("--tolerance", type=float, default=0.10, help="slowdown --check accepts")
    p.add_argument("--save-baseline", action="store_true", help="make this run the baseline")
    p.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE",
                   help="settings of the engine (EngineConfig), such as num_kv_blocks=512")
    if parts:
        p.add_argument("--only", nargs="+", choices=parts, help="the parts to measure (default: all)")
    a = p.parse_args()
    config = {k: ast.literal_eval(v) for k, v in (x.split("=", 1) for x in a.set)}
    only = getattr(a, "only", None)
    if only:
        config["only"] = only
        if a.save_baseline:
            p.error("--save-baseline needs all parts")

    import qwen4_cutile
    commit = git("rev-parse", "--short", "HEAD").strip() + ("-dirty" if git("status", "--porcelain", "src") else "")
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    print(f"{Path(qwen4_cutile.__file__).parent} on {gpu}")
    result = {"commit": a.tag or commit, "gpu": gpu, **measure(a.model, **config)}
    path = ROOT / "bench" / "results" / f"{prefix}{a.tag or commit}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=1) + "\n")

    problems = []
    if baseline.exists():
        base = json.loads(baseline.read_text())
        if only:
            base["values"] = {k: v for k, v in base["values"].items() if k in result["values"]}
        lines, problems = compare(base, result, a.tolerance)
        print(f"\nagainst {base['commit']} on {base['gpu']}:", *lines, sep="\n")
        slots = [r.get("expert_slots") for r in (base, result)]
        if None not in slots and slots[0] != slots[1]:
            print(f"expert slots: {slots[0]} -> {slots[1]}. They depend on the GPU memory other programs use too:"
                  " 5% more made 8 requests 10% faster")
        print("\n".join(["", *problems]) if problems else "\nno regression")
    elif a.check:
        sys.exit("no baseline: make one with --save-baseline")
    if a.save_baseline:
        baseline.write_text(json.dumps(result, indent=1) + "\n")
        print(f"saved as {baseline.relative_to(ROOT)}")
    elif a.check and problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
