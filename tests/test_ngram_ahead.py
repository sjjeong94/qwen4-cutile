"""N-gram row read-ahead of a chunked prefill (Qwen4Model._ngram_lookup): same rows as reading every
chunk when it comes, whatever the next step turns out to hold. Host only."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from qwen4_cutile.model.qwen4 import Qwen4Model

EOS = 7


class FakeRows:
    """RowReader over an in-memory table."""

    def __init__(self, table):
        self.table = table

    def read(self, jobs, out):
        for base, rows, outs in jobs:
            out[outs] = self.table[base + rows].view(np.uint8).reshape(len(rows), -1)


def batch(*seqs):
    """seqs: (slot, tokens, next tokens or None)"""
    return SimpleNamespace(host_seqs=[(s, len(t)) for s, t, _ in seqs],
                           host_tokens=np.concatenate([np.asarray(t, np.int64) for _, t, _ in seqs]),
                           host_next=[(s, n) for s, _, n in seqs if n is not None and len(n)])


class NgramAheadTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        table = rng.integers(0, 2**16, (800, 4), dtype=np.uint16)
        self.P = {"mult": np.array([3, 1000003, 777767777], np.int64), "sizes": np.full(4, 200, np.int64),
                  "offs": np.arange(4) * 200, "shards": [np.zeros((400, 4), np.uint16)] * 2, "tables": [0, 400]}
        m = self.m = Qwen4Model.__new__(Qwen4Model)
        m.cfg = SimpleNamespace(ngram_size=3, heads_per_ngram=2, eos_token_id=EOS)
        m.w = SimpleNamespace(rows=FakeRows(table))
        m._ple_hist, m._ahead, m._ahead_pool = {}, {}, ThreadPoolExecutor(1)
        self.addCleanup(m._ahead_pool.shutdown)
        self.ids = rng.integers(0, 40, 300)      # small vocabulary: eos inside and at chunk edges
        self.ids[[99, 100, 150]] = EOS
        self.want = self.look(batch((0, self.ids, None)))

    def look(self, b, cache=None):
        return self.m._ngram_lookup(1, self.P, b, cache or SimpleNamespace(ple_ids={}))

    def chunks(self, plan):
        """plan: (tokens in the step, tokens hinted for the next step)"""
        cache, got, p, ids = SimpleNamespace(ple_ids={}), [], 0, self.ids
        for n, hint in plan:
            got.append(self.look(batch((0, ids[p : p + n], ids[p + n : p + n + hint])), cache))
            p += n
        np.testing.assert_array_equal(np.concatenate(got), self.want[:p])

    def test_next_chunk_equal_shorter_longer(self):
        self.chunks([(100, 100), (100, 100), (100, 0)])
        self.chunks([(100, 100), (30, 100), (170, 0)])
        self.chunks([(100, 20), (150, 1), (50, 0)])

    def test_rows_come_from_the_read_ahead(self):
        cache = SimpleNamespace(ple_ids={})
        self.look(batch((0, self.ids[:100], self.ids[100:200])), cache)
        self.m._ahead[(1, 0)][1].result()
        self.m.w.rows = None                     # any further read would fail
        got = self.look(batch((0, self.ids[100:200], None)), cache)
        np.testing.assert_array_equal(got, self.want[100:200])

    def test_slot_reused_by_another_request(self):
        self.look(batch((0, self.ids[:100], self.ids[100:200])))
        other = self.ids[::-1].copy()            # slot 0 starts over with other tokens
        got = self.look(batch((0, other[:80], None)))
        np.testing.assert_array_equal(got, self.look(batch((5, other[:80], None))))

    def test_mixed_with_other_sequences(self):
        cache = SimpleNamespace(ple_ids={})
        self.look(batch((0, self.ids[:100], self.ids[100:150])), cache)
        got = self.look(batch((3, self.ids[:5], None), (0, self.ids[100:200], None), (4, self.ids[:1], None)), cache)
        np.testing.assert_array_equal(got, np.concatenate([self.want[:5], self.want[100:200], self.want[:1]]))


if __name__ == "__main__":
    unittest.main()
