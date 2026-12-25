"""The arrays of a ForwardBatch, which share one buffer, and their copy in the buffer of a decode graph."""
import unittest

import numpy as np

from qwen4_cutile.model.batch import ForwardBatch, SeqInput
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

BS = 64
NAMES = ("tokens", "positions", "slot_mapping", "tok_info", "tok_seq", "seq_info", "gdn_prefill", "gdn_chunks", "gdn_decode",
         "prefill_tiles", "decode_info", "logit_rows", "block_tables")


class BatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev.init()

    def check(self, batch, want):
        """want: name -> the rows before the padding, which is 0; None: no array."""
        spans = []
        for name in NAMES:
            a, w = getattr(batch, name), want[name]
            if w is None:
                self.assertIsNone(a, name)
                continue
            w, a = np.array(w), DT(a.buf, a.ptr, a.shape, a.strides, a.dtype)
            self.assertEqual(len(a.shape), w.ndim, name)
            self.assertEqual(a.shape[0], -(-len(w) // 16) * 16, name)
            got = a.numpy()
            np.testing.assert_array_equal(got[: len(w)], w, name)
            self.assertFalse(got[len(w) :].any(), name)
            self.assertEqual((a.ptr - batch.arrays.ptr) % 256, 0)
            spans.append((a.ptr, a.ptr + a.nbytes))
        spans.sort()
        self.assertTrue(all(e <= s for (_, e), (s, _) in zip(spans, spans[1:])))
        self.assertLessEqual(spans[-1][1], batch.arrays.ptr + batch.arrays.nbytes)

    def test_decode_step(self):
        """A request that verifies two drafts and one that decodes a token."""
        make = lambda tok, pos: ForwardBatch([SeqInput([tok, 8, 9], pos, 5, [3, 1, 2], decode=True, logit_rows=3, spare=11),
                                              SeqInput([tok + 1], 64, 6, [7, 0])], BS)
        table = np.zeros((16, 16), int)
        table[0, :3], table[1, :2] = [3, 1, 2], [7, 0]

        def want(tok, pos):
            at = [3, 1, 2][pos // BS] * BS + pos % BS
            return dict(
                tokens=[tok, 8, 9, tok + 1], positions=[[p] * 3 for p in (pos, pos + 1, pos + 2, 64)],
                slot_mapping=[at, at + 1, at + 2, 0], tok_info=[(0, 5), (1, 5), (2, 5), (0, 6)],
                tok_seq=[(0, pos), (0, pos + 1), (0, pos + 2), (1, 64)],
                seq_info=[(5, 0, 3, 0, -1, 0), (6, 3, 1, -1, -1, 0)], gdn_prefill=None, gdn_chunks=None,
                gdn_decode=[(5, 0, 3, 0, 11), (6, 3, 1, -1, -1)], prefill_tiles=None,
                decode_info=[(0, pos + 1, 0), (1, pos + 2, 0), (2, pos + 3, 0), (3, 65, 1)], logit_rows=[0, 1, 2, 3],
                block_tables=table)
        first, second = make(70, 10), make(50, 130)
        self.check(first, want(70, 10))
        self.check(second, want(50, 130))
        # as _DecodeGraph: the first step's arrays in a buffer of their own, then the second step's in the same places
        self.assertEqual(first.layout, second.layout)
        places = DT.empty(first.arrays.shape, "i32")
        places.copy_(second.arrays)
        first.place(places)
        self.check(first, want(50, 130))

    def test_prefill_step(self):
        """40 tokens of a prompt that continue at 60, without logits, and a decode token."""
        b = ForwardBatch([SeqInput(list(range(100, 140)), 60, 2, [4, 9], logit_rows=0), SeqInput([1], 0, 3, [6])], BS)
        table = np.zeros((16, 16), int)
        table[0, :2], table[1, 0] = [4, 9], 6
        pos = list(range(60, 100)) + [0]
        self.assertEqual(b.gdn_prefill.shape[1], 7)
        self.assertEqual(b.gdn_chunks.shape[1], 2)
        self.check(b, dict(
            tokens=list(range(100, 140)) + [1], positions=[[p] * 3 for p in pos],
            slot_mapping=[(4 if p < 64 else 9) * BS + p % BS for p in pos[:-1]] + [6 * BS],
            tok_info=[(j, 2) for j in range(40)] + [(0, 3)], tok_seq=[(0, p) for p in pos[:-1]] + [(1, 0)],
            seq_info=[(2, 0, 40, -1, -1, 0), (3, 40, 1, -1, -1, 0)],
            gdn_prefill=b.gdn_prefill.numpy()[: b.num_gdn_prefill], gdn_chunks=b.gdn_chunks.numpy()[: b.num_gdn_chunks],
            gdn_decode=[(3, 40, 1, -1, -1)], prefill_tiles=[(0, 0, 32, 60), (0, 32, 8, 92)], decode_info=[(40, 1, 1)],
            logit_rows=[40], block_tables=table))

    def test_no_logits(self):
        b = ForwardBatch([SeqInput([3], 5, 0, [1], logit_rows=0)], BS)
        self.assertIsNone(b.logit_rows)
        self.assertEqual(b.num_logit_rows, 0)


if __name__ == "__main__":
    unittest.main()
