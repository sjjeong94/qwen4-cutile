"""Incremental detokenization with stop-string handling."""

from tokenizers import Tokenizer


class IncrementalDetokenizer:
    """Turns a growing list of token ids into text deltas.

    Decodes only a short window (prefix_offset..) each step, and holds back text
    while it ends in an incomplete UTF-8 sequence or could still become a stop string.
    """

    def __init__(self, tokenizer: Tokenizer, stop: list[str], skip_special_tokens=True):
        self.tok = tokenizer
        self.stop = [s for s in stop if s]
        self.hold = max((len(s) for s in self.stop), default=1) - 1
        self.skip = skip_special_tokens
        self.ids: list[int] = []
        self.prefix_offset = 0
        self.read_offset = 0
        self.pending = ""     # decoded but not yet emitted (may be the start of a stop string)
        self.stopped = False

    def _decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=self.skip)

    def add(self, new_ids: list[int]) -> str:
        """Append tokens; return text safe to emit. Sets .stopped when a stop string hits."""
        self.ids.extend(new_ids)
        prefix = self._decode(self.ids[self.prefix_offset : self.read_offset])
        full = self._decode(self.ids[self.prefix_offset :])
        if len(full) > len(prefix) and not full.endswith("�"):
            self.pending += full[len(prefix) :]
            self.prefix_offset = self.read_offset
            self.read_offset = len(self.ids)
        return self._emit(final=False)

    def flush(self) -> str:
        """Emit everything left (end of generation)."""
        if not self.stopped:
            rest = self._decode(self.ids[self.prefix_offset :])
            prefix = self._decode(self.ids[self.prefix_offset : self.read_offset])
            self.pending += rest[len(prefix) :]
            self.read_offset = len(self.ids)
        return self._emit(final=True)

    def _emit(self, final: bool) -> str:
        if self.stopped:
            return ""
        for s in self.stop:
            k = self.pending.find(s)
            if k >= 0:
                out, self.pending = self.pending[:k], ""
                self.stopped = True
                return out
        if final or self.hold == 0:
            out, self.pending = self.pending, ""
            return out
        # keep a tail that might be the beginning of a stop string
        keep = 0
        for s in self.stop:
            for n in range(min(len(s) - 1, len(self.pending)), 0, -1):
                if self.pending.endswith(s[:n]):
                    keep = max(keep, n)
                    break
        out = self.pending[: len(self.pending) - keep]
        self.pending = self.pending[len(out) :]
        return out
