"""Which missed experts a decode step copies into the GPU cache (ExpertStore._admit). Host only."""

import unittest

import numpy as np

from qwen4_cutile.model.qwen4 import ExpertStore


class ExpertAdmissionTest(unittest.TestCase):
    def store(self, seqs):
        st = ExpertStore.__new__(ExpertStore)
        st.L, st.E, st.num_slots, st.routes_seqs = 4, 256, 0, seqs
        st._init_table()
        return st

    def admit(self, st, keys):
        return st._admit(np.array(keys, np.int64)).tolist()

    def test_few_requests_admit_every_miss(self):
        st = self.store(ExpertStore.FILTER_SEQS - 1)
        self.assertEqual(self.admit(st, [1, 515]), [1, 515])

    def test_many_requests_admit_the_second_miss_within_the_window(self):
        st = self.store(ExpertStore.FILTER_SEQS)
        a, b = 1, 515
        self.assertEqual(self.admit(st, [a, b]), [])
        self.assertEqual(self.admit(st, [a]), [a])
        for _ in range(ExpertStore.ADMIT_WINDOW - 2):
            self.admit(st, [])
        self.assertEqual(self.admit(st, [b]), [b])        # exactly ADMIT_WINDOW steps after its first miss
        for _ in range(ExpertStore.ADMIT_WINDOW):
            self.admit(st, [])
        self.assertEqual(self.admit(st, [a, b]), [])      # too long ago: counts as a first miss again
        self.assertEqual(self.admit(st, [a, b]), [a, b])

    def test_not_twice_while_the_copy_runs(self):
        st = self.store(1)
        st.inflight[1] = True
        self.assertEqual(self.admit(st, [1, 2]), [2])

    def test_at_most_max_admit(self):
        st = self.store(1)
        self.assertEqual(len(self.admit(st, [(0, e) for e in range(ExpertStore.MAX_ADMIT + 9)])), ExpertStore.MAX_ADMIT)


if __name__ == "__main__":
    unittest.main()
