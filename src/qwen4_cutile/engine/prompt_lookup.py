"""Prompt lookup: drafts copied from a request's own text (prompt and output so far). Edited code, corrected
documents and quotes repeat long parts of it, which the MTP would draft three tokens at a time."""

import numpy as np


class PromptLookup:
    """Finds the places where the end of a text occurred in it before. What followed there may follow again."""
    MIN = 8             # tokens that must match (4: JSON 11% slower, where a match says little about the next value)
    LONGEST = 32        # tokens compared at most, ...
    PLACES = 64         # ... at this many of the latest places
    BASE = np.uint64(0x9E3779B97F4A7C15)

    def __init__(self, ids):
        self.n = 0
        self.ids, self.keys = np.empty(0, np.int64), np.empty(0, np.uint64)   # keys[i]: hash of the MIN tokens up to i
        self.extend(ids)

    def extend(self, new):
        """Append tokens."""
        n, m = self.n, self.n + len(new)
        if m > len(self.ids):
            more = max(m, 1024)
            self.ids = np.concatenate([self.ids[:n], np.zeros(more, np.int64)])
            self.keys = np.concatenate([self.keys[:n], np.zeros(more, np.uint64)])
        self.ids[n:m] = new
        first = max(n, self.MIN - 1)
        if m > first:
            key = np.zeros(m - first, np.uint64)
            for j in range(self.MIN - 1, -1, -1):
                key = key * self.BASE + self.ids[first - j : m - j].view(np.uint64)
            self.keys[first:m] = key
        self.n = m

    def find(self) -> tuple[int, int]:
        """(tokens that match, position after them) of the place with the longest match, the latest one of equals; (0, 0)
        if fewer than MIN tokens match anywhere."""
        end, lo = self.n - 1, self.MIN - 1
        if end <= lo:
            return 0, 0
        at = np.flatnonzero(self.keys[lo:end] == self.keys[end])[-self.PLACES:, None] + lo
        if not len(at):
            return 0, 0
        back = np.arange(self.LONGEST)
        same = (self.ids[at - back] == self.ids[end - back]) & (at >= back)
        run = np.logical_and.accumulate(same, axis=1).sum(axis=1)
        k = len(run) - 1 - int(np.argmax(run[::-1]))
        return int(run[k]), int(at[k, 0]) + 1

    def draft(self, most: int) -> list[int]:
        """`most` tokens that may follow, half as many after a short match (only two lengths, as each takes a decode
        graph of its own), or none."""
        matched, pos = self.find()
        if matched < self.MIN:
            return []
        # (a text that repeats itself with a short period goes on like that)
        return np.resize(self.ids[pos : self.n], most if matched > most else most // 2).tolist()
