"""Copying a prefill layer's experts in one layer ahead (ExpertStore.begin_prefill .. end_prefill): who owns
each slot and what it holds, with fake streams and copies. Host only."""

import unittest
from collections import OrderedDict
from unittest import mock

import numpy as np

from qwen4_cutile.model import qwen4
from qwen4_cutile.model.qwen4 import ExpertStore


class ExpertPrefetchTest(unittest.TestCase):
    L, E, S = 6, 32, 80      # the last layer is the MTP's

    def setUp(self):
        patch = mock.patch.object(qwen4.dev, "stream", return_value=mock.MagicMock())
        patch.start()
        self.addCleanup(patch.stop)
        st = self.st = ExpertStore.__new__(ExpertStore)
        st.main_layers, st.L, st.E, st.num_slots = self.L - 1, self.L, self.E, self.S
        st.slot_of = np.full((self.L, self.E), -1, np.int32)
        st.last_tiles = np.zeros((self.L, self.E), np.int32)
        st.lru, st.free = OrderedDict(), list(range(self.S))
        st.pending, st.inflight, st.ring, st.staged = [], set(), [], {}
        st.hits = st.misses = 0
        st.copy_stream = mock.MagicMock()
        self.holds, self.copies, self.table = {}, 0, st.slot_of.copy()

        def copy(i, e, s, stream):
            if stream is st.copy_stream:   # copies on the compute stream are ordered with the table's upload
                self.assertFalse((self.table == s).any(), "a slot the table still points at was overwritten")
            self.holds[s] = (i, e)
            self.copies += 1
        st._copy = copy
        st._upload = lambda: self.table.__setitem__(slice(None), st.slot_of)
        for i in range(self.L):
            for e in range(self.S // self.L):
                s = st.free.pop()
                copy(i, e, s, None)
                st._enter(i, e, s)
        st._upload()

    def check(self, whole=False):
        st = self.st
        for i, e in zip(*np.nonzero(self.table >= 0)):
            self.assertEqual(self.holds[self.table[i, e]], (i, e))
        owned = list(st.lru.values()) + st.free + st.ring + [s for _, d in st.staged.values() for s in d.values()]
        self.assertEqual(sorted(owned), list(range(self.S)))
        if whole:
            self.assertEqual((st.ring, st.staged), ([], {}))
            self.assertEqual({k: s for k, s in st.lru.items()},
                             {(i, e): st.slot_of[i, e] for i, e in zip(*np.nonzero(st.slot_of >= 0))})

    def chunk(self, rng, tokens=ExpertStore.PREFETCH_MIN_TOKENS, layers=None):
        st = self.st
        st.begin_prefill(tokens)
        try:
            for i in range(layers or st.main_layers):
                used = np.sort(rng.permutation(self.E)[: rng.integers(1, self.E + 1)])
                st.ensure(i, used, rng.integers(1, 8, len(used)))
                self.check()
                st.prefetch(i + 1)
                self.check()
        finally:
            st.end_prefill()
        self.check(whole=True)

    def test_slots_stay_consistent(self):
        rng = np.random.default_rng(0)
        for _ in range(50):
            self.chunk(rng)
            self.st.ensure(self.L - 1, np.arange(9), np.full(9, 5))   # the MTP's pass: no prefetch
            self.check(whole=True)

    def test_a_failed_step_gives_the_slots_back(self):
        rng = np.random.default_rng(1)
        for n in range(1, self.L - 1):
            self.chunk(rng, layers=n)       # stops with layer n's copies started and not used

    def test_staged_expert_with_many_tiles_stays_without_a_second_copy(self):
        st = self.st
        st.begin_prefill(ExpertStore.PREFETCH_MIN_TOKENS)
        e = next(iter(st.staged[0][1]))
        n = self.copies
        st.ensure(0, np.array([e]), np.array([ExpertStore.COPY_MIN_TILES]))
        self.assertEqual(self.copies, n)
        self.assertIn((0, e), st.lru)
        st.end_prefill()
        self.check(whole=True)

    def test_short_chunks_do_not_prefetch(self):
        self.st.begin_prefill(ExpertStore.PREFETCH_MIN_TOKENS - 1)
        self.assertEqual((self.st.ring, self.st.staged), ([], {}))


if __name__ == "__main__":
    unittest.main()
