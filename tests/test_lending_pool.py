"""KV blocks lent to the expert cache (LendingPool), and where a block's arrays lie in an expert slot. Host only."""

import random
import unittest
from types import SimpleNamespace

from qwen4_cutile.engine.prefix_cache import LendingPool
from qwen4_cutile.model.qwen4 import Qwen4Cache, expert_shapes


class Store:
    def __init__(self):
        self.has, self.calls = set(), 0

    def lend(self, blocks):
        assert not self.has & set(blocks)
        self.has |= set(blocks)

    def reclaim(self, n):
        assert n <= len(self.has)
        self.calls += 1
        out = random.sample(sorted(self.has), n)
        self.has -= set(out)
        return out


class LendingPoolTest(unittest.TestCase):
    def test_no_block_is_lost_or_used_twice(self):
        random.seed(0)
        st, N = Store(), 100
        pool, held = LendingPool(N, st), []
        for _ in range(3000):
            pool.lend_idle()
            self.assertLess(len(pool.free), LendingPool.LEND_FROM)
            if random.random() < 0.5 and len(pool):
                held.append(pool.alloc(random.randint(1, len(pool))) if random.random() < 0.1 else
                            pool.alloc(min(len(pool), 3)))
            elif held:
                pool.decref(held.pop(random.randrange(len(held))))
            used = [b for h in held for b in h]
            self.assertEqual(sorted(used + list(pool.free) + list(st.has)), list(range(N)))
            self.assertEqual(len(pool), N - len(used))
            self.assertEqual(pool.lent, len(st.has))

    def test_growing_by_single_blocks_reclaims_rarely(self):
        st = Store()
        pool = LendingPool(200, st)
        pool.lend_idle()
        for _ in range(90):
            pool.alloc(1)
            pool.lend_idle()
        self.assertLessEqual(st.calls, 90 // LendingPool.KEEP)


class SharedLayoutTest(unittest.TestCase):
    CFG = SimpleNamespace(num_key_value_heads=2, head_dim=256, indexer_head_dim=128, indexer_group=4,   # 35B-A3B
                          hidden_size=2048, moe_intermediate_size=512, full_layers=list(range(3, 40, 4)))

    def test_a_block_fills_a_slot_without_overlaps(self):
        c = self.CFG
        size = {k: a * b if k.endswith("_p") else a * b * 2 for k, (a, b) in expert_shapes(c).items()}
        for mtp in (True, False):
            place, rest = Qwen4Cache.shared_layout(c, 64, mtp)
            nbytes = {"k": 64 * c.num_key_value_heads * c.head_dim * 2, "ik": 64 * c.indexer_head_dim * 2,
                      "ig": 64 // c.indexer_group * c.indexer_head_dim * 2}
            nbytes["v"] = nbytes["k"]
            end = dict.fromkeys(size, 0)
            for pool, off, n in sorted((p, o, nbytes[name]) for (name, _), (p, o) in place.items()):
                self.assertGreaterEqual(off, end[pool])
                end[pool] = off + n
                self.assertLessEqual(end[pool], size[pool])
            self.assertEqual(sum(nbytes[name] for name, _ in place) + rest, Qwen4Cache.bytes_per_block(c, 64, mtp))
        self.assertEqual(Qwen4Cache.shared_layout(c, 64, True)[1], 45056)

    def test_states_fill_the_weights_of_their_slots(self):
        """No two layers' matrices overlap, and they stay clear of the scales."""
        c = SimpleNamespace(**vars(self.CFG), linear_layers=[i for i in range(40) if i % 4 != 3], linear_key_head_dim=128,
                            linear_value_head_dim=128, linear_num_value_heads=32)
        size = {k: a * b for k, (a, b) in expert_shapes(c).items()}
        place, per = Qwen4Cache.state_layout(c)
        self.assertEqual((sorted(place), per), (c.linear_layers, 20))
        n, used = Qwen4Cache.recurrent_bytes(c) // len(place), {"gu_p": [], "dn_p": []}
        for pool, s in place.values():
            used[pool].append((s * size[pool], s * size[pool] + n))
        for pool, parts in used.items():
            parts.sort()
            self.assertTrue(all(a[1] <= b[0] for a, b in zip(parts, parts[1:])))
            self.assertEqual(parts[-1][1], per * size[pool])        # and nothing between them is left
            self.assertEqual(sum(b - a for a, b in parts), per * size[pool])
        self.assertIsNone(Qwen4Cache.state_layout(c, "f32"))

    def test_fp8_blocks_keep_their_own_memory(self):
        self.assertIsNone(Qwen4Cache.shared_layout(self.CFG, 64, True, "fp8"))


if __name__ == "__main__":
    unittest.main()
