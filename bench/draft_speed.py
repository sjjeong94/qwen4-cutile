"""Real speed with different drafts: of DFlash2 draft models, and against how many drafts are accepted.

    R="systemd-run --user --scope -p MemoryMax=26G uv run python bench/draft_speed.py"
    $R models models/dflash2-ko-lr1e-4 [MORE] [--requests 1 2 4 8]       # against RadixArk's, ~10 min
    $R mtp models/dflash2-ko-lr1e-4 [--requests 1 2 4 8]                # against the MTP, ~15 min
    $R acceptance                                                       # ~5 min, needs bench/drafts.py's results

models      tok/s (prompts included) for 8 prompts of a kind with so many requests at a time, settings as the server's with --draft
            dflash2 but no prefix cache, as every prompt comes more than once. The models take turns in the same engine: their
            weights are copied to the same place, so the expert cache is as large for each.
mtp         the same for one DFlash2 model against the MTP. Each needs an engine of its own: they are started in the order MTP,
            DFlash2, DFlash2, MTP, and the expert cache of each is as large as its memory leaves room for.
acceptance  decoding speed of one request with made-up drafts: each right with probability q if those before it are, and a
            fixed number of them verified. The draft model runs too. The output is the one that bench/drafts.py recorded.

Takes the prompts of draft_prompts.json, which the draft models are not trained on.
"""

import argparse
import json
import multiprocessing
import subprocess
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
PROMPTS = json.loads((ROOT / "bench" / "draft_prompts.json").read_text())
SWAPPED = ("fc", "hidden_norm", "norm", "layers", "context_kv", "q_norm", "k_norm", "select")     # a draft model's weights


def tensors(x):
    """The device tensors in nested lists, dicts and QWeights, always in the same order."""
    if isinstance(x, (list, tuple)):
        return [t for y in x for t in tensors(y)]
    if isinstance(x, dict):
        return [t for k in sorted(x) for t in tensors(x[k])]
    return [x.q, x.scale] if hasattr(x, "scale") else [x]


def host_copy(draft) -> dict:
    return {"gpu": [t.numpy(raw=True) for t in tensors([getattr(draft, k) for k in SWAPPED])],
            "before": draft.before, "after": draft.after}


def load(model_dir, hidden_size) -> dict:
    """A draft model's weights on the host, as serving has them on the GPU."""
    from qwen4_cutile.model.dflash2 import DFlash2
    no_embedding = np.zeros((1 << 18, 1), np.uint16)
    return host_copy(DFlash2(model_dir, no_embedding, hidden_size, contexts=1))


class Runner:
    def __init__(self, model_dir, draft="dflash2", **config):
        from qwen4_cutile.chat_template import ChatTemplate
        from qwen4_cutile.engine.engine import Engine, EngineConfig
        from qwen4_cutile.model.registry import tokenizer_dir
        self.engine = Engine(EngineConfig(model_dir, draft=draft, prefix_cache_slots=0, **config))
        self.template = ChatTemplate.from_file(tokenizer_dir(model_dir))
        self.engine.start()
        self.pending, forward = None, self.engine._forward

        def step(*args, **kwargs):          # the weights change between two steps, on the engine's thread
            if self.pending is not None:
                d, w = self.engine.model.draft, self.pending
                for t, a in zip(tensors([getattr(d, k) for k in SWAPPED]), w["gpu"], strict=True):
                    t.copy_from_host(a)
                d.before, d.after, self.pending = w["before"], w["after"], None
            return forward(*args, **kwargs)
        self.engine._forward = step

    def start(self, prompt, effort, tokens, seed, finished, **params):
        from qwen4_cutile.engine.request import Request, SamplingParams
        text = self.template.render([{"role": "user", "content": prompt}], reasoning_effort=effort)
        out = []

        def callback(o):
            out.extend(o.token_ids)
            if o.finished:
                finished(o.error)
        r = Request(self.engine.tokenizer.encode(text, add_special_tokens=False).ids,
                    SamplingParams(max_tokens=tokens, seed=seed, **SAMPLING, **params), callback)
        self.engine.add_request(r)
        return r, out

    def group(self, prompts, effort, tokens, seed, requests) -> tuple[list, float, dict]:
        """Answers to the prompts with so many requests at a time: (output tokens, seconds, what the engine counted)"""
        room, errors, outs = threading.Semaphore(requests), [], []

        def finished(error):
            if error:
                errors.append(error)
            room.release()
        before, t = dict(self.engine.stats), time.perf_counter()
        for n, q in enumerate(prompts):
            if not room.acquire(timeout=120):
                raise TimeoutError("a request did not finish")
            outs.append(self.start(q, effort, tokens, seed * 1000 + n, finished, ignore_eos=True)[1])
        for _ in range(requests):
            if not room.acquire(timeout=120):
                raise TimeoutError("a request did not finish")
        seconds = time.perf_counter() - t
        if errors:
            raise RuntimeError(errors[0])
        counted = ("steps", "spec_steps", "spec_drafted", "spec_accepted")
        return outs, seconds, {k: self.engine.stats[k] - before[k] for k in counted}


def link() -> str:
    return subprocess.check_output(["nvidia-smi", "--query-gpu=pcie.link.gen.current", "--format=csv,noheader"], text=True).strip()


GROUPS = [("korean", "off", PROMPTS["korean"][i : i + 8]) for i in range(0, 32, 8)]
GROUPS += [("korean, reasoning", "high", PROMPTS["korean"][:8]), ("english", "off", PROMPTS["english"]),
           ("code", "off", PROMPTS["code"])]


def measure(run, a, names, reps, weights=None) -> list[dict]:
    """A row for each group of prompts, number of requests, rep and name. weights: of the draft model of each name, if they
    take turns in this engine."""
    rows = []
    for rep in reps:                        # each answer once before: the first time reads n-gram rows from the disk
        for _, effort, prompts in GROUPS:
            run.group(prompts, effort, a.tokens, rep + 1, 8)
    for n in a.requests:
        for _ in range(2):                  # captures the graphs
            run.group(PROMPTS["math"] + PROMPTS["math"][:2], "off", 60, 0, n)
        print(f"{' / '.join(names)}: {n} at a time, PCIe Gen {link()}", flush=True)
        for rep in reps:
            for g, (kind, effort, prompts) in enumerate(GROUPS):
                turns = list(range(len(names)))
                for m in turns if (g + rep) % 2 == 0 else turns[::-1]:
                    if weights:
                        run.pending = weights[m]
                        run.group(PROMPTS["math"][:1], "off", 8, 0, 1)         # (so that copying the weights is not timed)
                    outs, seconds, counted = run.group(prompts, effort, a.tokens, rep + 1, n)
                    rows.append({"requests": n, "set": kind, "group": g, "rep": rep, "model": names[m], "seconds": seconds,
                                 "tokens": sum(map(len, outs)), "ids": outs, **counted})
    return rows


def save(rows, tag):
    path = ROOT / "bench" / "results" / f"draft-speed-{tag}.jsonl"
    path.parent.mkdir(exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def models(a):
    hidden = json.loads((Path(a.model) / "config.json").read_text())
    hidden = hidden.get("text_config", hidden)["hidden_size"]
    dirs = [a.model + "-Dflash2", *a.dirs]
    # in a process of its own, as CUDA's context belongs to the engine's thread here
    with ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as pool:
        weights = list(pool.map(load, dirs, [hidden] * len(dirs)))
    run = Runner(a.model, output_vocab=a.output_vocab)
    try:
        rows = measure(run, a, dirs, range(a.repeat), weights)
    finally:
        run.engine.shutdown()
    save(rows, a.tag)
    report(rows)


def one_engine(a, name, rep) -> list[dict]:
    run = Runner(a.model, output_vocab=a.output_vocab, **({"draft": "mtp"} if name == "MTP" else {"draft_model_dir": name}))
    try:
        rows = measure(run, a, [name], [rep])
        slots = run.engine.model.experts.num_slots
        print(f"{name}: {slots} expert slots", flush=True)
        return [{**r, "expert_slots": slots} for r in rows]
    finally:
        run.engine.shutdown()


def mtp(a):
    rows = []
    for rep in range(a.repeat):
        for name in ("MTP", a.dir) if rep % 2 == 0 else (a.dir, "MTP"):
            with ProcessPoolExecutor(1, multiprocessing.get_context("spawn")) as pool:      # (its end frees the GPU)
                rows += pool.submit(one_engine, a, name, rep).result()
            save(rows, a.tag)
    report(rows)


def report(rows):
    """Each model against the first one, 95% intervals over the pairs of groups of prompts."""
    dirs = sorted(dict.fromkeys(r["model"] for r in rows), key=lambda d: d != "MTP" and not d.endswith("-Dflash2"))
    rng = np.random.default_rng(0)
    print("\n| Requests | | tok/s | Model | tok/s | Speed | Verified per step and request | Accepted | Same output |\n"
          + "|---" * 9 + "|")
    for n in dict.fromkeys(r["requests"] for r in rows):
        for s in [*dict.fromkeys(r["set"] for r in rows), "all"]:
            of = [{(r["group"], r["rep"]): r for r in rows
                   if r["requests"] == n and r["model"] == d and s in (r["set"], "all")} for d in dirs]
            for d, new in zip(dirs[1:], of[1:]):
                pairs = [(of[0][k], new[k]) for k in new]
                x = np.array([[p[j][f] for p in pairs] for j in (0, 1) for f in ("tokens", "seconds")], float)
                gain = lambda i: (x[2, i].sum(-1) / x[3, i].sum(-1)) / (x[0, i].sum(-1) / x[1, i].sum(-1)) - 1
                lo, hi = np.percentile(gain(rng.integers(len(pairs), size=(4000, len(pairs)))), [2.5, 97.5])
                same = np.mean([a == b for p, q in pairs for a, b in zip(p["ids"], q["ids"])])
                each = lambda j, f: sum(p[j][f] for p in pairs) / max(1, sum(p[j]["spec_steps"] for p in pairs))
                change = lambda f: f"{each(0, f):.2f} -> {each(1, f):.2f}"
                print(f"| {n} | {s} | {x[0].sum() / x[1].sum():.1f} | {Path(d).name} | {x[2].sum() / x[3].sum():.1f} | "
                      f"{100 * gain(np.arange(len(pairs))):+.1f}% ({100 * lo:+.1f} to {100 * hi:+.1f}) | {change('spec_drafted')} | "
                      f"{change('spec_accepted')} | {100 * same:.0f}% |")


def acceptance(a):
    path = ROOT / "bench" / "results" / "drafts-base.jsonl"
    if not path.exists():
        raise SystemExit(f"no {path.relative_to(ROOT)}: run bench/drafts.py first")
    recorded = [json.loads(x) for x in open(path)]
    run = Runner(a.model, prompt_lookup=False)
    draft, now = run.engine.model.draft, {}
    finish = draft.finish

    def made_up(started):
        real, (row, q, n, request, log) = finish(started)[0][0], now["run"]
        r, ids, i = request[0], row["ids"], len(request[0].output_ids)
        log.append((time.perf_counter(), i))
        block = row["blocks"].get(str(i))
        if block is None or i + 7 > len(ids):
            return [(real, [0.0] * len(real))]
        candidates, others, *_ = block
        right = np.random.default_rng((recorded.index(row), i)).random(7) < q
        k = 7 if right.all() else int(right.argmin())
        tokens = ids[i : i + k]
        if k < 7:                       # a likely wrong one, and what the draft model had after that
            tokens = [*tokens, next(c for c in candidates[k] if c != ids[i + k]), *others[k + 1 :]]
        assert r.output_ids == ids[:i]
        return [(tokens, [1.0] * n + [0.0] * (7 - n))]
    draft.finish = made_up
    wait = threading.Event()

    def one(row, q, n, tokens):
        key = row["set"].split(",")[0]
        request, log, errors = [], [], []
        now["run"] = row, q, n, request, log
        wait.clear()

        def finished(error):
            errors.append(error)
            wait.set()
        # the request is known to the hook before the engine has it
        add = run.engine.add_request
        run.engine.add_request = lambda r: (request.append(r), add(r))
        try:
            run.start(row["prompt"], "high" if "reasoning" in row["set"] else "off", tokens,
                      PROMPTS[key].index(row["prompt"]) + 1, finished)
        finally:
            run.engine.add_request = add
        if not wait.wait(120) or errors[0]:
            raise RuntimeError(errors or "a request did not finish")
        return log[-1][1] - log[0][1], log[-1][0] - log[0][0], len(log) - 1
    sets = {}
    for r in recorded:
        sets.setdefault(r["set"], []).append(r)
    rows = [r for s, rs in sets.items() for r in rs[: 4 if s == "korean" else 2]]
    arms = [(0.0, 0)] + [(q, n) for n in (1, 2, 3, 5, 7) for q in (0.0, 0.5, 0.8, 1.0)]
    total = {arm: np.zeros(3) for arm in arms}
    try:
        for n in [*range(8)] * 2:               # captures the graphs
            one(rows[0], 0.7, n, 60)
        print(f"PCIe Gen {link()}", flush=True)
        for k in range(len(arms)):              # each prompt with each arm, in an order that spreads them over the run
            for j, row in enumerate(rows):
                arm = arms[(k * 5 + j * 4) % len(arms)]
                total[arm] += one(row, *arm, a.tokens)
    finally:
        run.engine.shutdown()
    print("\n| Verified | Right | Tokens per step | ms per step | tok/s |\n" + "|---" * 5 + "|")
    for (q, n), (tokens, seconds, steps) in total.items():
        print(f"| {n} | {100 * q:.0f}% | {tokens / steps:.2f} | {1e3 * seconds / steps:.2f} | {tokens / seconds:.0f} |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "models" / "Qwen4-35B-A3B"))
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("models", "mtp"):
        c = sub.add_parser(name)
        if name == "models":
            c.add_argument("dirs", nargs="+", help="directories of draft models")
        else:
            c.add_argument("dir", help="directory of the draft model")
        c.add_argument("--requests", type=int, nargs="+", default=[1, 2, 4, 8], help="at a time")
        c.add_argument("--tokens", type=int, default=160, help="per answer")
        c.add_argument("--repeat", type=int, default=2, help="with other seeds, and in the other order")
        c.add_argument("--output-vocab", default="ko-en")
        c.add_argument("--tag", default=name, help="name of the results file")
    c = sub.add_parser("acceptance")
    c.add_argument("--tokens", type=int, default=120, help="per answer")
    a = p.parse_args()
    {"models": models, "mtp": mtp, "acceptance": acceptance}[a.command](a)
