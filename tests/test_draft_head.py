"""The subset LM head for MTP drafts (engine/draft_head.py)."""

import unittest

import numpy as np

from qwen4_cutile.engine.draft_head import SubsetHead, _script, first_rows, select_tokens, take_rows


class FakeTokenizer:
    TEXTS = ["a", " the", "한", "中", "é", "ж", "の", "국어", "\ufffd", "1+", "漢字", "<s>"]

    def get_vocab_size(self):
        return len(self.TEXTS)

    def get_added_tokens_decoder(self):
        return {11: "<s>"}

    def decode_batch(self, ids, skip_special_tokens):
        return [self.TEXTS[i[0]] for i in ids]


class DraftHeadTest(unittest.TestCase):
    def test_scripts(self):
        got = [_script(t) for t in FakeTokenizer.TEXTS[:-1]]
        self.assertEqual(got, ["common", "common", "hangul", "cjk", "common", "other", "cjk", "hangul", "common",
                               "common", "cjk"])

    def test_selection_order(self):
        tok = FakeTokenizer()
        self.assertEqual(select_tokens(tok, 4, cjk=1).tolist(), [2, 3, 7, 11])      # special, Hangul, 1 CJK
        self.assertEqual(select_tokens(tok, 9, cjk=1).tolist(), [0, 1, 2, 3, 4, 7, 8, 9, 11])
        self.assertEqual(select_tokens(tok, 99, cjk=1).tolist(), list(range(12)))   # no token twice

    def test_covers_looks_at_the_last_tokens(self):
        h = SubsetHead(None, np.arange(10), 100)
        n, k = h.WINDOW, h.MAX_OUTSIDE
        self.assertTrue(h.covers([], []))
        self.assertTrue(h.covers([], [1] * n + [50] * k))
        self.assertFalse(h.covers([], [1] * n + [50] * (k + 1)))
        self.assertTrue(h.covers([50] * n, [1] * n))
        self.assertFalse(h.covers([50] * n, [1]))      # the prompt counts until the output fills the window

    def test_rows_give_the_full_heads_logits(self):
        from qwen4_cutile.kernels.gemm import Q4Weight, QWeight, matmul
        from qwen4_cutile.runtime import device as dev
        from qwen4_cutile.runtime.tensor import DeviceTensor as DT

        dev.device().set_current()
        rng = np.random.default_rng(0)
        w = DT.from_numpy(rng.standard_normal((512, 256)).astype(np.float32), "bf16")
        x = DT.from_numpy(rng.standard_normal((16, 256)).astype(np.float32), "bf16")
        ids = np.sort(rng.choice(512, 128, replace=False))
        for head in (w, QWeight.quantize(w), Q4Weight.quantize(w)):
            full, part = DT.empty((16, 512), "f32"), DT.empty((16, 128), "f32")
            matmul(x, head, full)
            matmul(x, take_rows(head, ids), part)
            np.testing.assert_array_equal(part.numpy(), full.numpy()[:, ids])
            matmul(x, first_rows(head, 128), part)
            np.testing.assert_array_equal(part.numpy(), full.numpy()[:, :128])


if __name__ == "__main__":
    unittest.main()
