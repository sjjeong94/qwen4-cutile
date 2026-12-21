"""Qwen4-35B-A3B numpy reference vs HF transformers (f32). Slow (~2 min, ~6 min with the long prompt);
needs models/Qwen4-35B-A3B.

The HF logits come from `bench/qwen4_hf_stream.py golden` (and `golden --long-file`), which needs the
torch environment, so they are not tracked; the comparisons skip when bench/results lacks them.
The prefill-vs-decode check needs only the checkpoint.
"""

import os
import unittest
from pathlib import Path

import numpy as np

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")
RESULTS = Path(__file__).resolve().parents[1] / "bench" / "results"


def cos_rows(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


@unittest.skipUnless(os.path.isdir(MODEL), "model not downloaded")
class Qwen4ReferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen4_cutile.model.qwen4_reference import Qwen4Reference
        cls.ref = Qwen4Reference(MODEL)

    def check(self, hf, ref):
        c = cos_rows(hf, ref)
        print(f"\n  {len(c)} positions: cos min {c.min():.7f}, max |diff| {np.abs(hf - ref).max():.2e}")
        self.assertGreater(c.min(), 0.99999)
        np.testing.assert_array_equal(hf.argmax(-1), ref.argmax(-1))

    @unittest.skipUnless((RESULTS / "qwen4-golden.npz").exists(), "no HF golden logits")
    def test_prompts_match_hf(self):
        from qwen4_cutile.model.qwen4_reference import RefState
        g = np.load(RESULTS / "qwen4-golden.npz")
        n = 0
        while f"ids{n}" in g:
            self.check(g[f"logits{n}"], self.ref.forward(g[f"ids{n}"], RefState()))
            n += 1

    @unittest.skipUnless((RESULTS / "qwen4-golden-long.npz").exists(), "no HF golden logits (long)")
    def test_long_prompt_matches_hf(self):
        """Past the indexer budget: queries attend to the top 512 groups of 4 keys, not to everything.

        Not every position can match here. Over 2400 tokens, f32 rounding (HF on the GPU, numpy on the
        CPU) flips a near-tied router choice now and then (first at layer 20, token 215 on this
        prompt; layers 0-19 agree to cosine 0.9999998 at all 2400 positions). A flipped expert changes
        that token's hidden state, and attention and the DeltaNet carry it to later tokens. So this
        checks the typical position, not the worst one."""
        from qwen4_cutile.model.qwen4_reference import RefState
        g = np.load(RESULTS / "qwen4-golden-long.npz")
        keep = int(g["keep"])
        hf, ref = g["logits"], self.ref.forward(g["ids"], RefState())[-keep:]
        c = cos_rows(hf, ref)
        agree = (hf.argmax(-1) == ref.argmax(-1)).mean()
        print(f"\n  {keep} positions: cos median {np.median(c):.7f}, min {c.min():.5f}, argmax agree {agree:.3f}")
        self.assertGreater(np.median(c), 0.9999)
        self.assertGreaterEqual(agree, 0.9)

    def test_decode_matches_prefill(self):
        from qwen4_cutile.model.qwen4_reference import RefState
        ids = [785, 6722, 315, 9625, 374, 12095, 13, 576, 6722, 315, 9856, 374]
        full = self.ref.forward(ids, RefState())
        st = RefState()
        steps = [self.ref.forward(ids[:8], st)] + [self.ref.forward(ids[j : j + 1], st) for j in range(8, len(ids))]
        c = cos_rows(full, np.concatenate(steps))
        self.assertGreater(c.min(), 0.999999)


if __name__ == "__main__":
    unittest.main()
