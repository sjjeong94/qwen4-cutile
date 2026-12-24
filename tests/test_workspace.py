"""The allocator for prefill temporaries (runtime/tensor.py Workspace). Host only."""

import random
import unittest

from qwen4_cutile.runtime.tensor import Workspace


class WorkspaceTest(unittest.TestCase):
    REGIONS = [(1 << 20, 64 * 256), (1 << 24, 16 * 256)]

    def test_pieces_never_overlap_and_all_memory_comes_back(self):
        rng, ws, live = random.Random(0), Workspace(self.REGIONS), []
        for _ in range(4000):
            if live and rng.random() < 0.5:
                live.pop(rng.randrange(len(live)))
            else:
                n = rng.randint(1, 5000)
                p = ws.alloc(n)
                if p is not None:
                    self.assertGreaterEqual(p.size, n)
                    self.assertTrue(any(a <= p.at and p.at + p.size <= a + m for a, m in self.REGIONS))
                    self.assertTrue(all(p.at + p.size <= q.at or q.at + q.size <= p.at for q in live))
                    live.append(p)
                del p
            self.assertEqual(ws.live, len(live))
        self.assertGreater(ws.missed, 0)
        live.clear()
        self.assertEqual(ws.holes, dict(self.REGIONS))

    def test_the_smallest_hole_that_fits(self):
        ws = Workspace(self.REGIONS)
        a = ws.alloc(16 * 256)
        self.assertEqual(a.at, 1 << 24)
        self.assertIsNone(ws.alloc(65 * 256))


if __name__ == "__main__":
    unittest.main()
