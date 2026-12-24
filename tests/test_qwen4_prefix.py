"""Qwen4 prefix caching on the GPU model (~2 min; needs models/Qwen4-35B-A3B and ~18 GB of free RAM).
Run it in its own unit, as tests/test_qwen4_model.py.

A prompt is prefilled with a snapshot at a block boundary (the GDN conv + recurrent state and the PLE
conv state go to a snapshot row); another slot then starts from that snapshot, shares the KV blocks
before it (attention and indexer keys) and gets the n-gram context from the prompt
(Qwen4Cache.load_host_state). Its logits after the remaining tokens must match the full prefill's.
Both runs round the state at the snapshot point (as the engine does whether or not a row is free),
so they differ only in chunking (kernel tiles), not in what is computed.
"""

import os
import unittest

import numpy as np

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")
LONG = "bench/results/qwen4-golden-long.npz"


def cos_rows(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


@unittest.skipUnless(os.path.isdir(MODEL), "model not downloaded")
class Qwen4PrefixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen4_cutile.engine.engine import EngineConfig
        from qwen4_cutile.model.qwen4 import Qwen4Model
        cls.model = Qwen4Model(MODEL, weight_dtype=EngineConfig.weight_dtype, reserve_bytes=3 * 2**30)

    @classmethod
    def tearDownClass(cls):
        cls.model.experts.close()

    def resume(self, ids, snap_at, blocks, rows=40):
        from qwen4_cutile.engine.prefix_cache import BlockPool, Entry, PrefixCache
        from qwen4_cutile.model.batch import ForwardBatch, SeqInput
        from qwen4_cutile.model.qwen4 import Qwen4Cache
        m, bs = self.model, 64
        nb = max(blocks) + 8
        cache = Qwen4Cache(m.cfg, 3, nb)
        pc = PrefixCache(m.cfg, cache, BlockPool(nb), 2, bs)
        row = pc.free_snaps.popleft()
        # full prefill in slot 0 (chunks of at most 2048 tokens), the snapshot inside a chunk
        full, start = None, 0
        while start < len(ids):
            n = min(2048, len(ids) - start)
            snap = (row, snap_at - start) if start < snap_at <= start + n else None
            b = ForwardBatch([SeqInput(ids[start : start + n], start, 0, list(blocks), logit_rows=min(rows, n),
                                       snapshot=snap)], bs)
            full = m.step(b, cache, snapshots=pc.snapshots).logits.numpy()[: min(rows, n)]
            start += n
        # slot 1: from the snapshot, the shared blocks, its own blocks after them
        k = snap_at // bs
        own = [b + 1 for b in range(max(blocks), max(blocks) + len(blocks) - k)]
        cache.reset_slot(1)
        pc.load(Entry(snap_at, list(blocks[:k]), row), 1, ids)
        b = ForwardBatch([SeqInput(ids[snap_at:], snap_at, 1, list(blocks[:k]) + own, logit_rows=rows)], bs)
        res = m.step(b, cache).logits.numpy()[:rows]
        c = cos_rows(full, res)
        same = (full.argmax(-1) == res.argmax(-1)).mean()
        return c, same

    def test_short(self):
        """300 tokens, snapshot at 256 (all four PLE n-gram heads see the context across it)."""
        ids = [(i * 7919) % 50000 + 1000 for i in range(300)]
        c, same = self.resume(ids, 256, list(range(5, 10)))
        print(f"\nprefix 256/300: cosine min {c.min():.6f}, argmax agree {same:.3f}")
        self.assertGreater(c.min(), 0.999)
        self.assertGreaterEqual(same, 0.95)

    @unittest.skipUnless(os.path.exists(LONG), "no long prompt")
    def test_sparse(self):
        """~2400 tokens (the indexer selects past 2051), snapshot at 2304 after a 2048-token chunk."""
        ids = np.load(LONG)["ids"].tolist()
        blocks = [int(b) for b in np.random.default_rng(2).permutation(48)[:40]]
        c, same = self.resume(ids, 2304, blocks)
        print(f"\nprefix 2304/{len(ids)}: cosine min {c.min():.6f}, argmax agree {same:.3f}")
        self.assertGreater(c.min(), 0.999)
        self.assertGreaterEqual(same, 0.95)


if __name__ == "__main__":
    unittest.main()
