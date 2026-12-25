"""KV blocks on the GPU and in host memory (TieredPool), what of the latter prefill copies (HostTier.runs), and how
a step's selection and attention are split for long contexts (ForwardBatch._mask_parts, tile_runs). Host only."""
import random
import unittest
from collections import Counter

from qwen4_cutile.engine.prefix_cache import BlockPool, TieredPool
from qwen4_cutile.model.batch import ForwardBatch, select_rows
from qwen4_cutile.model.qwen4 import HostTier


class TieredPoolTest(unittest.TestCase):
    def test_where_blocks_go(self):
        pool = TieredPool(BlockPool(8), 32)
        self.assertEqual(len(pool), 40)
        self.assertEqual(pool.alloc(3), [0, 1, 2])
        self.assertEqual(pool.alloc(10, long=True), list(range(8, 18)))         # not from the GPU's five
        spill = pool.alloc(7)
        self.assertEqual(spill, [3, 4, 5, 6, 7, 18, 19])
        pool.decref(spill)
        self.assertEqual((len(pool.gpu), len(pool.host)), (5, 22))
        last = pool.alloc(25, long=True)                                        # more than the host has left
        self.assertEqual(sum(b < 8 for b in last), 3)

    def test_random(self):
        rng, pool, held = random.Random(0), TieredPool(BlockPool(50), 200), []
        for _ in range(3000):
            n = rng.randrange(1, 60)
            if n <= len(pool) and rng.random() < 0.6:
                b = pool.alloc(n, long=rng.random() < 0.5)
                self.assertEqual(len(set(b)), n)
                held.append(b)
                if rng.random() < 0.3:          # shared, as by the prefix cache
                    pool.incref(b[: n // 2])
                    held.append(b[: n // 2])
            elif held:
                pool.decref(held.pop(rng.randrange(len(held))))
            use = Counter(b for h in held for b in h)
            self.assertEqual(len(pool), 250 - len(use))
            for b, k in use.items():
                self.assertEqual(pool.gpu.ref[b] if b < 50 else pool.host.ref[b - 50], k)


class RunsTest(unittest.TestCase):
    def test_runs(self):
        t = HostTier.__new__(HostTier)
        t.first = 100
        self.assertEqual(t.runs([3, 99]), [])
        self.assertEqual(t.runs({5, 100, 101, 102, 104, 120, 121}), [(0, 5), (20, 22)])     # 103 is copied along


class MaskPartsTest(unittest.TestCase):
    def test_parts_cover_every_row_once(self):
        tiles, decode, row = [], [], 0
        for i in range(150):            # full tiles, short ones, and decode tokens between them
            if i % 7 == 3:
                decode.append((row, 0, 0))
                row += 1
            else:
                n = 32 if i % 5 else 11
                tiles.append((0, row, n, 0))
                row += n
        for groups in (2048, 32768, 131072, 262144):
            mask_rows, score_rows = select_rows(groups)
            self.assertLessEqual(mask_rows * groups, 2**27)
            parts = ForwardBatch._mask_parts(tiles, decode, groups)
            at = [0, 0, 0]
            for r0, nr, t0, nt, inner in parts:
                self.assertEqual([r0, t0], at[:2])
                self.assertLessEqual(nr, mask_rows)
                self.assertEqual(sum(p[3] for p in inner), nt)
                for p in inner:
                    self.assertEqual([p[0], p[2], p[4]], at)
                    self.assertLessEqual(p[1], score_rows)
                    self.assertEqual(p[1], sum(t[2] for t in tiles[p[2] : p[2] + p[3]]) + p[5])
                    at = [at[0] + p[1], at[1] + p[3], at[2] + p[5]]
                self.assertEqual(at[0], r0 + nr)
            self.assertEqual(at, [row, len(tiles), len(decode)])

    def test_tile_runs(self):
        b = ForwardBatch.__new__(ForwardBatch)
        tiles = [(8000, 32), (8160, 32), (8191, 32), (8192, 5), (0, 32), (32, 9), (90000, 32), (8191, 1), (8192, 1)]
        b.host_tiles = [(0, 32 * i, n, p) for i, (p, n) in enumerate(tiles)]        # of several sequences
        self.assertEqual(b.tile_runs(0, 9, 8192),
                         [(0, 2, False), (2, 2, True), (4, 2, False), (6, 1, True), (7, 1, False), (8, 1, True)])
        self.assertEqual(b.tile_runs(3, 4, 8192), [(3, 1, True), (4, 2, False), (6, 1, True)])
        self.assertEqual(b.tile_runs(3, 0, 8192), [])


if __name__ == "__main__":
    unittest.main()
