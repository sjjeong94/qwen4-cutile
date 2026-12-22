"""Which missed experts a decode step copies into the GPU cache (ExpertStore._admit). Host only."""

import unittest

from qwen4_cutile.model.qwen4 import ExpertStore


class ExpertAdmissionTest(unittest.TestCase):
    def store(self, tokens):
        st = ExpertStore.__new__(ExpertStore)
        st.step, st.last_miss, st.inflight, st.routes_n = 0, {}, set(), tokens
        return st

    def test_few_tokens_admit_every_miss(self):
        st = self.store(ExpertStore.FILTER_TOKENS - 1)
        self.assertEqual(st._admit([(0, 1), (2, 3)]), [(0, 1), (2, 3)])

    def test_many_tokens_admit_the_second_miss_within_the_window(self):
        st = self.store(ExpertStore.FILTER_TOKENS)
        a, b = (0, 1), (2, 3)
        self.assertEqual(st._admit([a, b]), [])
        self.assertEqual(st._admit([a]), [a])
        for _ in range(ExpertStore.ADMIT_WINDOW - 2):
            st._admit([])
        self.assertEqual(st._admit([b]), [b])        # exactly ADMIT_WINDOW steps after its first miss
        for _ in range(ExpertStore.ADMIT_WINDOW):
            st._admit([])
        self.assertEqual(st._admit([a, b]), [])      # too long ago: counts as a first miss again
        self.assertEqual(st._admit([a, b]), [a, b])

    def test_not_twice_while_the_copy_runs(self):
        st = self.store(1)
        st.inflight = {(0, 1)}
        self.assertEqual(st._admit([(0, 1), (0, 2)]), [(0, 2)])

    def test_at_most_max_admit(self):
        st = self.store(1)
        self.assertEqual(len(st._admit([(0, e) for e in range(ExpertStore.MAX_ADMIT + 9)])), ExpertStore.MAX_ADMIT)


if __name__ == "__main__":
    unittest.main()
