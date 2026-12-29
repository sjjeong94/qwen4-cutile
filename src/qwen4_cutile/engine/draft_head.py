"""LM head over part of the vocabulary, for MTP drafts.

The head is read once per draft: on the 248K-token vocabulary 1.33 ms, twice per ~20 ms step. The model
verifies every draft with its full head, so a draft head may leave tokens out: a token it lacks is
never drafted (the draft is rejected) and the output stays the same. Text that needs many tokens it
lacks, e.g. in a script it leaves out, would lose more accepted drafts than the smaller head saves:
covers() tells, and the engine then drafts with the full head.
"""

import numpy as np

from qwen4_cutile.kernels.gemm import Q4Weight, QWeight
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

SUBSET_TOKENS = 65536
CJK_TOKENS = 12288        # of them at most this many with Chinese characters or kana

HANGUL = ((0x1100, 0x11FF), (0x3130, 0x318F), (0xAC00, 0xD7A3))
CJK = ((0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xF900, 0xFAFF))
LATIN = ((0x0000, 0x024F), (0x1E00, 0x1EFF))


def _script(text: str) -> str:
    """"common" (Latin letters, digits, symbols, partial UTF-8), "hangul", "cjk" or "other"."""
    if text.isascii():
        return "common"
    kinds = set()
    for ch in text:
        c = ord(ch)
        for name, ranges in (("hangul", HANGUL), ("cjk", CJK), ("common", LATIN)):
            if any(a <= c <= b for a, b in ranges):
                kinds.add(name)
                break
        else:
            kinds.add("other" if ch.isalpha() else "common")
    return next(k for k in ("other", "cjk", "hangul", "common") if k in kinds)


def select_tokens(tokenizer, n: int = SUBSET_TOKENS, cjk: int = CJK_TOKENS, column=None) -> np.ndarray:
    """n sorted token ids: the special tokens, every Hangul token (their ids are high: they were added
    late, so ids do not rank them), the first `cjk` with Chinese characters or kana, and the first
    common ones. Within a script, low ids are roughly the frequent tokens (the order of the merges).
    column: of an OutputVocab, to select only from its tokens."""
    size = tokenizer.get_vocab_size()
    special = sorted(t for t in tokenizer.get_added_tokens_decoder() if t < size)
    texts = tokenizer.decode_batch([[t] for t in range(size)], skip_special_tokens=False)
    by = {k: [] for k in ("common", "hangul", "cjk", "other")}
    skip = set(special)
    for t, text in enumerate(texts):
        if t not in skip:
            by[_script(text)].append(t)
    if column is not None:
        special, by = [t for t in special if column[t] >= 0], {k: [t for t in v if column[t] >= 0] for k, v in by.items()}
    order = special + by["hangul"] + by["cjk"][:cjk] + by["common"] + by["cjk"][cjk:] + by["other"]
    return np.sort(np.asarray(order[:n], np.int64))


def take_rows(w, ids: np.ndarray):
    """The rows ids (output tokens) of an LM head weight, in the same format."""
    up = lambda a, dtype: DT.from_numpy(np.ascontiguousarray(a), dtype)
    if isinstance(w, QWeight):
        return QWeight(up(w.q.numpy()[ids], "i8"), up(w.scale.numpy()[:, ids], "f32"), w.a8)
    if isinstance(w, Q4Weight):
        return Q4Weight(up(w.p.numpy()[ids], "u8"), up(w.scale.numpy()[:, ids], "f32"))
    return up(w.numpy(raw=True)[ids], "bf16")


def first_rows(w, n: int):
    """The first n rows of an LM head weight, in the same memory."""
    if isinstance(w, QWeight):
        return QWeight(w.q[:n], w.scale[:, :n], w.a8)
    if isinstance(w, Q4Weight):
        return Q4Weight(w.p[:n], w.scale[:, :n])
    return w[:n]


class SubsetHead:
    WINDOW, MAX_OUTSIDE = 32, 6

    def __init__(self, weight, ids: np.ndarray, vocab_size: int):
        """weight: the head's rows for the token ids `ids`."""
        self.weight, self.ids = weight, ids
        inside = np.zeros(vocab_size, np.uint8)
        inside[ids] = 1
        self.inside = inside.tobytes()

    def covers(self, prompt_ids: list[int], output_ids: list[int]) -> bool:
        """Whether at most MAX_OUTSIDE of the last WINDOW tokens (prompt, then output) are missing here. With a quarter
        missing (Japanese) the lost drafts cancel the faster head: 104 tok/s either way."""
        last = (prompt_ids[-self.WINDOW :] + output_ids[-self.WINDOW :])[-self.WINDOW :]
        return len(last) - sum(self.inside[t] for t in last) <= self.MAX_OUTSIDE
