"""The training loop, its validation, and a comparison of the training pass with serving's."""

import logging
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from qwen4_cutile.engine.draft_head import select_tokens
from qwen4_cutile.model.dflash2 import DFlash2
from qwen4_cutile.model.registry import tokenizer_dir
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32
from qwen4_cutile.runtime.tensor import DeviceTensor as DT
from qwen4_cutile.training import kernels as K
from qwen4_cutile.training.data import Dataset
from qwen4_cutile.training.model import SELECTOR, TABLES, Model

log = logging.getLogger(__name__)


def load_model(model_dir, draft_dir, train=True) -> Model:
    """The draft model, with the main model's embedding and the rows of its LM head that the engine drafts with."""
    dev.init()
    st = SafetensorsDir(model_dir)
    ids = select_tokens(Tokenizer.from_file(str(tokenizer_dir(model_dir) / "tokenizer.json")))
    embed = next(k for k in st.keys() if k.endswith("embed_tokens.weight") and "visual" not in k)
    return Model(draft_dir, st.get(embed), st.get("lm_head.weight")[ids], ids, train)


# ---- measures
def valid(batch) -> np.ndarray:
    """[A, 8]: whether there is something to propose."""
    return batch.top_p.sum(-1) > 0


def reach(stats: np.ndarray) -> np.ndarray:
    """[A, 8]: the probability that all drafts before each are accepted (1 for the first draft, row 1)."""
    accept = stats[:, 1:, 2]
    return np.concatenate([np.ones((len(accept), 2)), np.cumprod(accept, 1)[:, :-1]], 1)


def weights(stats, there, floor: float) -> np.ndarray:
    """What each row counts in the loss: as much as it is reached, but at least `floor`; 1 in all."""
    w = np.where(there, floor + (1 - floor) * reach(stats), 0)
    w[:, 0] = 0
    return (w / max(w.sum(), 1e-9)).astype(np.float32)


def validate(model: Model, batches) -> dict:
    """tokens: expected tokens per step if all 7 drafts are verified, over every position. first: probability that the first
    draft is accepted. own: the draft model's own probability for it. right, candidate: it is the main model's most likely
    token, or that is among the candidates."""
    parts = []
    for b in batches:
        s, there = model.forward(b), valid(b)
        full = there[:, 1:].all(1)
        tokens = 1 + (reach(s)[:, 1:] * s[:, 1:, 2]).sum(1)
        parts.append(np.stack([tokens, s[:, 1, 2], s[:, 1, 3], s[:, 1, 5], s[:, 1, 4], s[:, 1, 0], s[:, 1, 1]], 1)[full])
    model.tape = None
    return dict(zip(("tokens", "first", "own", "right", "candidate", "unary", "selector"), np.concatenate(parts).mean(0).tolist()))


def show(x: dict) -> str:
    return ", ".join(f"{k} {v:.3f}" for k, v in x.items())


# ---- training
def train(model: Model, data: Dataset, out, *, epochs: float = 1.0, steps: int | None = None, lr: float = 3e-5, table_lr: float = 1e-5,
          blocks: int = 256, accumulate: int = 4, warmup: int = 50, floor: float = 0.1, selector_share: float = 1.0, pull: float = 0.0,
          decay: float = 0.998, every: int = 100, validation_batches: int = 16, samples=None, seed: int = 0) -> dict:
    """samples: indices to train on (default: all but those for validation). The moving average of the weights is validated
    and saved in `out` whenever it is the best so far. -> the best validation"""
    rng = np.random.default_rng(seed)
    samples = data.split(False) if samples is None else samples
    positions = sum(len(data.anchors(i)) for i in samples)
    total = steps or max(1, int(epochs * positions / (blocks * accumulate)))
    held = [b for b, _ in zip(data.batches(data.split(True), blocks, np.random.default_rng(1)), range(validation_batches))]
    log.info("%d positions in %d answers, %d updates; %d batches for validation", positions, len(samples), total, len(held))

    def endless():
        while True:
            n = 0
            for b in data.batches(samples, blocks, rng):
                n += 1
                yield b
            if not n:
                raise ValueError("too little data for a batch")

    def check(step) -> dict:
        nonlocal best
        if not held:
            return {}
        model.use_average()
        try:
            x = validate(model, held)
            log.info("validation after %d: %s", step, show(x))
            if out and step and (not best or x["tokens"] > best["tokens"]):
                best = {"step": step, **x}
                model.save(out)
        finally:
            model.use_average()
        return x

    best, stream, begin, recent = {}, endless(), time.perf_counter(), []
    start = check(0)
    train_begin = time.perf_counter()
    for step in range(1, total + 1):
        for _ in range(accumulate):
            b = next(stream)
            s, there = model.forward(b), valid(b)
            w = weights(s, there, floor)
            model.backward(w, selector_share)
            recent.append([(s[..., 0] * w).sum(), (s[..., 1] * w).sum(), s[:, 1, 2].mean()])
        rate = min(1.0, step / max(1, warmup)) * max(0.1, 1 - 0.9 * step / total)
        size = model.update(lr * rate, table_lr * rate, pull=pull, decay=decay, scale=1 / accumulate)
        if step % min(every, 20) == 0 or step == total:
            dev.sync()
            seconds = time.perf_counter() - train_begin
            log.info("%d/%d: unary %.3f, selector %.3f, first draft accepted %.3f, gradient %.2f, %.2f s per update", step, total,
                     *np.mean(recent, 0), size, seconds / step)
            recent = []
        if step % every == 0 or step == total:
            t = time.perf_counter()
            check(step)
            train_begin += time.perf_counter() - t
    log.info("%.0f s; before: %s; best: %s", time.perf_counter() - begin, show(start), show(best))
    if out and not held:
        model.use_average()
        model.save(out)
        model.use_average()
    return {"before": start, "best": best}


# ---- the training pass against serving's
def choices(model: Model, last: np.ndarray) -> np.ndarray:
    """After forward(): the 7 tokens that serving would propose for each block, each the best after the one before."""
    t = model.tape
    A = len(last)
    values, columns, s = (t[k].numpy().reshape(A, K.BLOCK, -1) for k in ("cv", "ci", "s"))
    ids, before, after = model.head_ids.numpy(), *(model.w[k].numpy() for k in TABLES)
    out, prev = np.zeros((A, K.BLOCK - 1), np.int64), last
    for j in range(1, K.BLOCK):
        tokens = ids[columns[:, j]]
        z = values[:, j] + np.einsum("akr,ar,ar->ak", after[tokens], before[prev], s[:, j])
        prev = out[:, j - 1] = tokens[np.arange(A), z.argmax(1)]
    return out


def compare(model: Model, data: Dataset, draft_dir, embed, blocks: int = 256, rows: str = "int8") -> dict:
    """How often both propose the same for random positions of the data. The model must have the weights in draft_dir."""
    rng = np.random.default_rng(2)
    b = next(iter(data.batches(range(len(data.samples)), blocks, rng)))
    model.forward(b)
    mine = choices(model, b.tokens[:, 0])
    model.tape = None
    d = DFlash2(draft_dir, embed, model.H, contexts=1)
    theirs = []
    for (lo, hi), pos, token in zip(b.spans, b.starts, b.tokens[:, 0]):
        n = min(hi - lo, model.window)
        if n:
            x = np.zeros((-(-n // 16) * 16, model.H), np.float32)
            x[:n] = bf16_to_f32(b.context[hi - n : hi])
            d.store(DT.from_numpy(x), list(range(n)), list(range(pos - n, pos)), [0] * n)
        started = d.start([(0, int(pos - n), int(pos), int(token))], K.BLOCK - 1, model.head, model.head_ids.numpy())
        theirs.append(d.finish(started)[0][0])
    same = mine == np.array(theirs)
    return {"first": float(same[:, 0].mean()), "all": float(same.all(1).mean()),
            "later, if those before agree": float(same[:, 1:][np.cumprod(same, 1)[:, :-1] > 0].mean())}
