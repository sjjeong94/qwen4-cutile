"""Copying experts in for a prefill step (ExpertStore.begin_prefill .. end_prefill) and between decode steps
(maintain): who owns each slot and what it holds, with fake streams and copies. Host only."""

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
        st.usage = np.zeros((self.L, self.E), np.float32)
        st.uncopied = {}
        st.spare = np.full((self.L, ExpertStore.SPARE), -1, np.int32)
        st.routes_event, st.step, st.last_miss, st.K = None, 0, {}, 2
        st.lru, st.free = OrderedDict(), list(range(self.S))
        st.pending, st.inflight, st.ring, st.staged = [], set(), [], {}
        st.hits = st.misses = 0
        st.copy_stream = mock.MagicMock()
        self.holds, self.copies, self.table = {}, 0, st.slot_of.copy()

        def copy(i, e, s, stream):
            if stream is st.copy_stream:   # copies on the compute stream are ordered with the table's upload
                # (its own entry may be there already: the GEMMs that read it wait for the copy)
                self.assertLessEqual(set(zip(*np.nonzero(self.table == s))), {(i, e)}, "overwrote a slot in use")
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
            if (i, e) not in st.uncopied:
                self.assertEqual(self.holds[self.table[i, e]], (i, e))
        owned = list(st.lru.values()) + st.free + st.spare[st.spare >= 0].tolist() + [
            s for _, items in st.pending for *_, s in items]
        owned +=st.ring + [s for _, d in st.staged.values() for s in d.values()]
        self.assertEqual(sorted(owned), list(range(self.S)))
        if whole:
            self.assertEqual((st.ring, st.staged, st.uncopied), ([], {}, {}))
            self.assertEqual(dict(st.lru), {(i, e): st.slot_of[i, e] for i, e in zip(*np.nonzero(st.slot_of >= 0))})

    def layer(self, i, used, tiles, fail=False, rows=None):
        """What Qwen4Model._moe does; checks that a group's experts are in place when its GEMMs start."""
        groups = self.st.ensure(i, used, tiles, tiles if rows is None else rows)
        self.assertEqual(sorted(j for g, _ in groups for j in g), list(range(len(used))))
        self.check()
        for g, group in groups:
            if fail and isinstance(group, list):
                raise RuntimeError
            self.st.ready(group)
            for e in used[g]:
                if self.table[i, e] >= 0:
                    self.assertEqual(self.holds[self.table[i, e]], (i, e))
        self.st.prefetch(i + 1)
        self.check()

    def chunk(self, rng, tokens, stop=None):
        self.st.begin_prefill(tokens)
        self.check()
        try:
            for i in range(self.st.main_layers):
                used = np.sort(rng.permutation(self.E)[: rng.integers(1, self.E + 1)])
                self.layer(i, used, rng.integers(1, 8, len(used)), fail=i == stop)
        except RuntimeError:
            pass
        finally:
            self.st.end_prefill()
        self.check(whole=True)

    def test_slots_stay_consistent(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            self.chunk(rng, int(rng.choice([17, 100, 300, 4096])))
            self.st.begin_prefill(100, self.L - 1, self.L - 1)       # the MTP's pass
            self.layer(self.L - 1, np.arange(9), np.full(9, 5))
            self.st.end_prefill()
            self.check(whole=True)

    def decode_step(self, rng, tokens, seqs):
        """A decode step as the device runs it: reads the table, fills spare slots; then the read-back."""
        st = self.st
        st.maintain()
        self.check()
        used = np.stack([np.concatenate([rng.permutation(self.E)[: st.K] for _ in range(tokens)])
                         for _ in range(self.L)]).astype(np.int32)
        fill = np.full_like(st.spare, -1)
        for i in range(st.main_layers):
            miss = [e for e in dict.fromkeys(used[i].tolist()) if self.table[i, e] < 0]
            for r, e in enumerate(miss[: ExpertStore.SPARE]):
                self.assertFalse((self.table == st.spare[i, r]).any())
                fill[i, r], self.holds[st.spare[i, r]] = e, (i, e)
        st.routes_host, st.fill_host = used, fill
        st.routes_event, st.routes_n, st.routes_seqs = mock.MagicMock(), tokens, seqs

    def test_decode_steps_keep_every_slot(self):
        """Experts stored by the GEMMs, asynchronous copies that finish later or in between, prefills."""
        rng, st = np.random.default_rng(2), self.st
        st.spare = np.array([[st._take_slot() if i < st.main_layers and r < 2 else -1
                              for r in range(ExpertStore.SPARE)] for i in range(self.L)], np.int32)
        st._upload()
        st.copy_stream.record = lambda: mock.MagicMock(is_done=bool(rng.random() < 0.4))
        with mock.patch.object(ExpertStore, "SPARE", 2):
            for n in range(300):
                for ev, _ in st.pending:
                    ev.is_done |= bool(rng.random() < 0.4)
                seqs = int(rng.choice([1, 4]))
                self.decode_step(rng, seqs if seqs > 1 else int(rng.integers(1, 5)), seqs)
                if n % 20 == 19:
                    st.maintain()
                    self.chunk(rng, 100)

    def test_a_failed_step_gives_the_slots_back(self):
        rng = np.random.default_rng(1)
        for n in range(30):
            self.chunk(rng, 100, stop=n % self.st.main_layers)

    def test_each_expert_is_copied_once_and_one_with_many_tiles_stays(self):
        st, few = self.st, ExpertStore.COPY_MIN_TILES - 1
        st.begin_prefill(17)          # 1 expert ahead per layer
        e = next(iter(st.staged[0][1]))
        a, b = [x for x in range(self.E) if st.slot_of[0, x] < 0 and x != e][:2]
        ahead = set(st.staged)
        n, used = self.copies, np.array(sorted((e, a, b)))
        self.layer(0, used, np.where(used == b, few, few + 1), rows=np.zeros(3))
        self.assertEqual(self.copies - n, 2 + (1 not in ahead))
        self.assertTrue((0, e) in st.lru and (0, a) in st.lru and (0, b) not in st.lru)
        st.end_prefill()
        self.check(whole=True)

    def test_an_expert_many_tokens_chose_stays(self):
        st = self.st
        st.begin_prefill(1000)
        a, b = [x for x in range(self.E) if st.slot_of[0, x] < 0][:2]
        n = int(1000 * ExpertStore.KEEP_SHARE)
        self.layer(0, np.array([a, b]), np.ones(2, int), rows=np.array([n, n - 1]))
        self.assertTrue((0, a) in st.lru and (0, b) not in st.lru)
        st.end_prefill()
        self.check(whole=True)

    def test_prefetches_the_most_used_uncached_experts(self):
        st = self.st
        want = np.nonzero(st.slot_of[0] < 0)[0][[3, 7]]
        st.usage[0, want] = 1
        st.begin_prefill(2 * ExpertStore.TOKENS_PER_AHEAD)
        self.assertEqual(sorted(st.staged[0][1]), sorted(want))
        st.end_prefill()


if __name__ == "__main__":
    unittest.main()
