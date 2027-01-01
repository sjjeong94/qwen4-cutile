"""Where the DFlash2 draft model fails, and how many tokens per step it gives. Not a speed measurement.

    systemd-run --user --scope -p MemoryMax=26G uv run python bench/drafts.py [--draft-model DIR] [--tag NAME]
    uv run python bench/drafts.py --report bench/results/drafts-NAME.jsonl

Sampled as the server does by default, with a fixed seed. The drafts of each step are recorded but
not verified, so that there is a block of 7 for every position of the output, and the output is the same for every draft
model. From the records:
  first draft   against the main model's most likely token: proposed, or why not (not among the 16 candidates, or there and
                not chosen)
  tokens/step   simulated: verify while the drafts' probability together is at least 0.3, accept those that are the output

draft_prompts.json is the held-out set for fine-tuned draft models: keep them out of the training data.
"""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}
PROMPTS = json.loads((ROOT / "bench" / "draft_prompts.json").read_text())
SETS = [(name, name, "off") for name in PROMPTS] + [("korean, reasoning", "korean", "high")]
REASONING_PROMPTS = 8


def record(a) -> Path:
    from qwen4_cutile.chat_template import ChatTemplate
    from qwen4_cutile.engine.engine import Engine, EngineConfig
    from qwen4_cutile.engine.request import Request, SamplingParams
    from qwen4_cutile.model.registry import tokenizer_dir
    # two requests at a time: a pass of the draft model has room for two whole blocks
    engine = Engine(EngineConfig(a.model, draft="dflash2", draft_model_dir=a.draft_model, prompt_lookup=False,
                                 prefix_cache_slots=0, max_num_seqs=2))
    engine.start()
    draft = engine.model.draft
    start, finish, engine._max_drafts = draft.start, draft.finish, lambda: draft.most
    blocks, asked = {}, []          # blocks: request id -> output index of the first proposed token -> block

    def starting(requests, most, *args):
        assert most == draft.most
        owner = {c[0]: i for i, c in engine._contexts.items()}
        running = {r.id: r for r in engine.running}
        asked[:] = [running[owner[slot]] for slot, *_ in requests]
        return start(requests, most, *args)

    def recording(started):
        (_, columns), _, last, L, ids = started
        out, cols = finish(started), columns.numpy()[: len(last) * L]      # (the other rows are padding)
        cols = cols if ids is None else np.asarray(ids)[cols]
        for b, (r, (tokens, probs)) in enumerate(zip(asked, out, strict=True)):
            assert r.output_ids[-1] == last[b]
            # candidates (best first by the main model's head), choices, probabilities, with the whole vocabulary?
            blocks.setdefault(r.id, {})[len(r.output_ids)] = (cols[b * L + 1 : (b + 1) * L].tolist(), tokens,
                                                              [round(p, 4) for p in probs], ids is None)
        return [(tokens, [0.0] * len(probs)) for tokens, probs in out]      # too unlikely to be verified
    draft.start, draft.finish = starting, recording
    path = ROOT / "bench" / "results" / f"drafts-{a.tag}.jsonl"
    path.parent.mkdir(exist_ok=True)
    template = ChatTemplate.from_file(tokenizer_dir(a.model))
    jobs = []
    for name, key, effort in SETS:
        prompts = PROMPTS[key] if effort == "off" else PROMPTS[key][:REASONING_PROMPTS]
        for n, q in enumerate(prompts[: a.limit]):
            text = template.render([{"role": "user", "content": q}], reasoning_effort=effort)
            ids, lps, done, errors = [], [], threading.Event(), []

            def callback(o, ids=ids, lps=lps, done=done, errors=errors):
                ids.extend(o.token_ids)
                lps.extend(o.logprobs or [])
                if o.error:
                    errors.append(o.error)
                if o.finished:
                    done.set()
            r = Request(engine.tokenizer.encode(text, add_special_tokens=False).ids,
                        SamplingParams(max_tokens=a.tokens, seed=n + 1, logprobs=20, **SAMPLING), callback)
            jobs.append((name, q, r.id, ids, lps, done, errors))
            engine.add_request(r)
    try:
        t = time.perf_counter()
        with open(path, "w") as f:
            for name, q, rid, ids, lps, done, errors in jobs:
                if not done.wait(600) or errors:
                    raise RuntimeError(errors or "a request did not finish")
                assert all(e[0] == i for e, i in zip(lps, ids))
                f.write(json.dumps({
                    "set": name, "prompt": q, "ids": ids, "top": [[[i, round(p, 4)] for i, p in e[2]] for e in lps],
                    "pieces": engine.tokenizer.decode_batch([[i] for i in ids], skip_special_tokens=False),
                    "blocks": blocks.pop(rid, {})}) + "\n")
        n = sum(len(j[3]) for j in jobs)
        print(f"{n} tokens in {time.perf_counter() - t:.0f} s", file=sys.stderr, flush=True)
    finally:
        engine.shutdown()
    return path


def kept(top) -> dict:
    """{token: probability} that the main model samples with."""
    ids, p = [i for i, _ in top], np.exp([x for _, x in top])
    p = p / p.sum()
    n = int(np.searchsorted(np.cumsum(p), SAMPLING["top_p"])) + 1
    return dict(zip(ids[:n], p[:n] / p[:n].sum()))


def kind(piece: str) -> str:
    hangul = any("가" <= c <= "힣" or "ㄱ" <= c <= "ㆎ" for c in piece)
    if hangul:
        return "Hangul, starts a word" if piece[0].isspace() else "Hangul, continues"
    if "\ufffd" in piece:
        return "part of a character"
    return "Latin letters" if any(c.isalpha() for c in piece) else "digits, symbols, spaces"


def first_drafts(r):
    """For each output position with a block: (kind, proposed is top, top among candidates, top is the best candidate,
    proposed is the output, top is the output, probability of acceptance, model's probability for its proposal)"""
    for i, (cands, tokens, probs, _) in r["blocks"].items():
        i = int(i)
        if i >= len(r["top"]):
            continue
        top, p = r["top"][i][0][0], kept(r["top"][i])
        yield (kind(r["pieces"][i]), tokens[0] == top, top in cands[0], cands[0][0] == top, tokens[0] == r["ids"][i],
               top == r["ids"][i], p.get(tokens[0], 0.0), probs[0])


def simulate(r, least=0.3) -> tuple[int, int, int]:
    """(tokens, steps, verified drafts) of decoding this output."""
    blocks, ids = {int(k): v for k, v in r["blocks"].items()}, r["ids"]
    i, tokens, steps, verified = min(blocks), 0, 0, 0
    while i in blocks and i + 8 <= len(ids):
        _, draft, probs, _ = blocks[i]
        n = int((np.cumprod(probs) >= least).sum())
        a = 0
        while a < n and draft[a] == ids[i + a]:
            a += 1
        i, tokens, steps, verified = i + a + 1, tokens + a + 1, steps + 1, verified + n
    return tokens, steps, verified


def report(path):
    rows = [json.loads(x) for x in open(path)]
    sets = list(dict.fromkeys(r["set"] for r in rows))
    pct = lambda x: f"{100 * np.mean(x):.0f}%" if len(x) else "-"
    print("First draft, against the main model's most likely token (T) and the output (sampled):")
    print("| | Positions | T proposed | T a candidate, not chosen | T no candidate | T the best candidate | Output proposed | "
          "Ceiling (T is the output) | Expected acceptance |\n|" + "---|" * 9)

    def line(name, d):
        k, hit, among, best, right, ceiling, accept, _ = zip(*d)
        hit, among = np.array(hit), np.array(among)
        print(f"| {name} | {len(d)} | {pct(hit)} | {pct(among & ~hit)} | {pct(~among)} | {pct(best)} | {pct(right)} | "
              f"{pct(ceiling)} | {pct(accept)} |")
    data = {s: [x for r in rows if r["set"] == s for x in first_drafts(r)] for s in sets}
    for s in sets:
        line(s, data[s])
    print("\nKorean answers, by kind of output token:")
    for k in sorted({x[0] for x in data.get("korean", [])}):
        line(k, [x for x in data["korean"] if x[0] == k])
    print("\nCalibration of the first draft: the model's probability -> expected acceptance (positions)")
    for s in sets:
        p, acc = np.array([x[7] for x in data[s]]), np.array([x[6] for x in data[s]])
        cells = [(lo, (p >= lo) & (p < hi)) for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01))]
        print(f"  {s}: " + ", ".join(f"{lo}+: {p[m].mean():.2f} -> {acc[m].mean():.2f} ({m.sum()})" for lo, m in cells if m.any()))
    print("\nDraft j right, if those before it were (T proposed / T among the candidates / positions):")
    for s in sets:
        out = []
        for j in range(7):
            hit, among = [], []
            for r in (r for r in rows if r["set"] == s):
                for i, (cands, tokens, _, _) in r["blocks"].items():
                    i = int(i)
                    if i + j < len(r["top"]) and tokens[:j] == r["ids"][i : i + j]:
                        top = r["top"][i + j][0][0]
                        hit.append(tokens[j] == top)
                        among.append(top in cands[j])
            out.append(f"{pct(hit)}/{pct(among)}/{len(hit)}")
        print(f"  {s}: " + "  ".join(out))
    print("\nSimulated decoding (95% interval over the prompts):")
    rng = np.random.default_rng(0)
    for s in sets:
        x = np.array([simulate(r) for r in rows if r["set"] == s])
        x = x[x[:, 1] > 0]
        boot = [(lambda y: y[0] / y[1])(x[rng.integers(len(x), size=len(x))].sum(0)) for _ in range(2000)]
        t, n, v = x.sum(0)
        print(f"  {s}: {t / n:.2f} tokens/step ({np.percentile(boot, 2.5):.2f} to {np.percentile(boot, 97.5):.2f}), "
              f"{v / n:.2f} drafts verified, {n} steps, {len(x)} prompts")
    missing = sum(max(0, len(r["top"]) - 1 - sum(int(i) < len(r["top"]) for i in r["blocks"])) for r in rows)
    print(f"\nOutput positions after the first without a block: {missing}")
    full = [v[3] for r in rows for v in r["blocks"].values()]
    print(f"Drafted with all tokens of the vocabulary: {pct(full)} of the positions")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "models" / "Qwen4-35B-A3B"))
    p.add_argument("--draft-model", help="directory of the draft model (default: RadixArk's)")
    p.add_argument("--tag", default="base", help="name of the results file")
    p.add_argument("--tokens", type=int, default=200, help="per prompt at most")
    p.add_argument("--limit", type=int, help="prompts per set at most")
    p.add_argument("--report", help="only report on this results file")
    a = p.parse_args()
    report(a.report or record(a))
