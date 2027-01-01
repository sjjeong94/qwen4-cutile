"""Training data on disk: answers of the main model, with its hidden states and its likely tokens at each position.

A directory with samples.jsonl (a line per answer) and arrays with a row per token of the prompts and answers, one after the
other. Rows are only appended, and a sample counts once its line is written, so collecting can stop and go on at any time.
"""

import json
import zlib
from pathlib import Path

import numpy as np

from qwen4_cutile.training.kernels import BLOCK, B
from qwen4_cutile.training.model import Batch

TOP = 20            # likely tokens kept per position
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": TOP}      # the server's defaults for this model
VALIDATION = 20     # one in this many prompts is for validation


def _arrays(hidden_size):
    return {"tokens": (np.int32, ()), "context": (np.uint16, (hidden_size,)), "top_ids": (np.int32, (TOP,)), "top_lp": (np.float32, (TOP,))}


class Writer:
    def __init__(self, path, hidden_size: int):
        self.path, self.arrays = Path(path), _arrays(hidden_size)
        self.path.mkdir(parents=True, exist_ok=True)
        self.samples = read_samples(self.path)
        self.rows = sum(s["tokens"] for s in self.samples)
        self.files = {}
        for name, (dtype, shape) in self.arrays.items():
            f = self.files[name] = open(self.path / f"{name}.bin", "ab")
            f.truncate(self.rows * np.dtype(dtype).itemsize * int(np.prod(shape, dtype=int)))     # (of a sample cut short)
            f.seek(0, 2)
        self.index = open(self.path / "samples.jsonl", "a")

    def add(self, prompt: str, prompt_tokens: int, known: int, **arrays):
        """arrays: as in _arrays, a row per token. known: how many of them, from the first on, have a context."""
        n = len(arrays["tokens"])
        for name, (dtype, shape) in self.arrays.items():
            x = np.ascontiguousarray(arrays[name], dtype)
            assert x.shape == (n, *shape), (name, x.shape)
            self.files[name].write(x.tobytes())
            self.files[name].flush()
        s = {"prompt": prompt, "tokens": n, "prompt_tokens": prompt_tokens, "known": known}
        self.index.write(json.dumps(s, ensure_ascii=False) + "\n")
        self.index.flush()
        self.samples.append(s)
        self.rows += n

    def close(self):
        for f in (*self.files.values(), self.index):
            f.close()


def read_samples(path) -> list[dict]:
    f = Path(path) / "samples.jsonl"
    return [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []


def likely(lp: np.ndarray) -> np.ndarray:
    """Log probabilities [..., TOP], the largest first -> the probabilities that the server samples with (top-k, then top-p)."""
    p = np.exp(lp.astype(np.float64))
    p /= np.maximum(p.sum(-1, keepdims=True), 1e-30)
    p = np.where(np.cumsum(p, -1) - p < SAMPLING["top_p"], p, 0)
    return (p / np.maximum(p.sum(-1, keepdims=True), 1e-30)).astype(np.float32)


class Dataset:
    def __init__(self, path, hidden_size: int, window: int):
        self.samples, self.window, at = read_samples(path), window, 0
        for s in self.samples:
            s["at"] = at
            at += s["tokens"]
        self.x = {name: np.memmap(Path(path) / f"{name}.bin", dtype, "r", shape=(at, *shape)) for name, (dtype, shape) in
                  _arrays(hidden_size).items()}

    def split(self, validation: bool) -> list[int]:
        """Indices of the samples of a part. By prompt, so that the same one is never in both."""
        return [i for i, s in enumerate(self.samples) if (zlib.crc32(s["prompt"].encode()) % VALIDATION == 0) == validation]

    def anchors(self, i: int) -> range:
        """Where the last token known may be: the drafter starts after the first token of an answer, needs the context of all
        before, and a token to propose."""
        s = self.samples[i]
        return range(s["prompt_tokens"], min(s["known"], s["tokens"] - 2) + 1)

    def batches(self, samples: list[int], blocks: int, rng, run: int = 32):
        """Batches that visit every position of these samples once, in random order, as runs of up to `run` neighbours (which
        share their context). Positions that do not fill a last batch are left out."""
        runs = []
        for i in samples:
            a = self.anchors(i)
            first = a.start - int(rng.integers(run)) if len(a) else a.stop
            runs += [(i, max(a.start, x), min(a.stop, x + run)) for x in range(first, a.stop, run) if x + run > a.start]
        runs = [runs[k] for k in rng.permutation(len(runs))]
        part, room = [], blocks
        for i, start, stop in runs:
            while start < stop:
                n = min(room, stop - start)
                part.append((i, start, start + n))
                start, room = start + n, room - n
                if not room:
                    yield self.batch(part)
                    part, room = [], blocks

    def batch(self, parts: list[tuple[int, int, int]]) -> Batch:
        """parts: (sample, first and end position of the last token known)"""
        context, positions, spans, starts, tokens, ids, probs, row = [], [], [], [], [], [], [], 0
        for i, start, stop in parts:
            s = self.samples[i]
            at, n = s["at"], s["tokens"]
            lo = max(0, start - self.window)
            context.append(self.x["context"][at + lo : at + stop - 1])
            positions.append(np.arange(lo, stop - 1))
            p = np.arange(start, stop)
            spans.append(np.stack([np.full(len(p), row), row + p - lo], 1))
            row += stop - 1 - lo
            starts.append(p)
            own = p[:, None] + np.arange(BLOCK)
            there, own = own < n, at + np.minimum(own, n - 1)
            tokens.append(np.where(there, self.x["tokens"][own], 0))
            ids.append(self.x["top_ids"][own])
            probs.append(likely(self.x["top_lp"][own]) * there[..., None])
        T = max(B, -(-row // B) * B)
        x = np.zeros((T, self.x["context"].shape[1]), np.uint16)
        np.concatenate(context, out=x[:row])
        where = np.zeros(T, np.int64)
        where[:row] = np.concatenate(positions)
        return Batch(x, where, np.concatenate(spans), np.concatenate(starts), np.concatenate(tokens), np.concatenate(ids),
                     np.concatenate(probs))
