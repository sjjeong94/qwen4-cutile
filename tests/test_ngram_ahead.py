"""N-gram row read-ahead of prefill chunks and decode steps (Qwen4Model.read_ahead, _ngram_lookup): same
rows as reading them when the step comes, whatever it turns out to hold. Host only."""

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

    def ahead(self, cache, *items):
        self.m._read_ahead(1, self.P, cache, list(items))

    def wait(self, slot):
        for rows, _, _ in self.m._ahead[(1, slot)][1]:
            rows()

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
        self.wait(0)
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


    def test_decode_drafts_added_one_by_one(self):
        """The last token, then each draft: every token is read once and the step reads nothing."""
        cache = SimpleNamespace(ple_ids={})
        self.look(batch((0, self.ids[:98], None)), cache)   # the next tokens hold two eos
        for n in (1, 2, 2, 3):
            self.ahead(cache, (0, self.ids[98 : 98 + n]))
        self.wait(0)
        self.assertEqual([n for _, _, n in self.m._ahead[(1, 0)][1]], [1, 1, 1])
        rows, self.m.w.rows = self.m.w.rows, None
        got = self.look(batch((0, self.ids[98:101], None)), cache)
        np.testing.assert_array_equal(got, self.want[98:101])
        self.m.w.rows = rows

    def test_decode_step_with_fewer_more_or_other_tokens(self):
        for took in (1, 2, 4):
            cache = SimpleNamespace(ple_ids={})
            self.look(batch((0, self.ids[:98], None)), cache)
            self.ahead(cache, (0, self.ids[98:99]))
            self.ahead(cache, (0, self.ids[98:101]))
            got = self.look(batch((0, self.ids[98 : 98 + took], None)), cache)
            np.testing.assert_array_equal(got, self.want[98 : 98 + took])
        cache = SimpleNamespace(ple_ids={})
        self.look(batch((0, self.ids[:98], None)), cache)
        self.ahead(cache, (0, [39, 39]))
        self.ahead(cache, (0, self.ids[98:100]))            # replaces the other tokens
        got = self.look(batch((0, self.ids[98:100], None)), cache)
        np.testing.assert_array_equal(got, self.want[98:100])

    def test_decode_batch_shares_one_read(self):
        cache = SimpleNamespace(ple_ids={})
        self.look(batch((0, self.ids[:50], None), (1, self.ids[:70], None)), cache)
        self.ahead(cache, (0, self.ids[50:51]), (1, self.ids[70:71]))
        self.assertIs(self.m._ahead[(1, 0)][1][0][0], self.m._ahead[(1, 1)][1][0][0])
        got = self.look(batch((1, self.ids[70:71], None), (0, self.ids[50:51], None)), cache)
        np.testing.assert_array_equal(got, self.want[[70, 50]])


if __name__ == "__main__":
    unittest.main()
