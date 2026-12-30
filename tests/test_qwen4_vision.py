"""The vision encoder on real weights against HF transformers. Needs models/Qwen4-35B-A3B and the embeddings that
bench/qwen4_vision_golden.py writes in an environment with torch; without them only sizes and failures are checked (~10 s)."""
import os
import unittest

import numpy as np

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")
GOLDEN = "bench/results/qwen4-vision-golden.npz"


def cosines(a, b):
    return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)


@unittest.skipUnless(os.path.isdir(MODEL), "model not downloaded")
class VisionEncoderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen4_cutile.model.vision import VisionEncoder
        from qwen4_cutile.runtime import device as dev
        dev.init()
        cls.encoder = VisionEncoder(MODEL)

    def test_sizes(self):
        self.assertEqual(self.encoder.grid(64, 320), (2, 10))
        for size in (48, 64), (64, 0), (100, 64):
            self.assertRaises(ValueError, self.encoder.grid, *size)

    def test_together(self):
        """Images in one run have the same bits as each alone, and the run has the pauses of one."""
        rng, calls = np.random.default_rng(0), []
        px = [rng.integers(0, 256, (h, w, 3)).astype(np.uint8) for h, w in ((256, 256), (32, 96), (480, 640), (256, 256))]
        together = self.encoder.encode(px, lambda: calls.append(1))
        self.assertEqual(len(calls), len(self.encoder.blocks) - 1)
        for p, got in zip(px, together, strict=True):
            np.testing.assert_array_equal(got, self.encoder.encode([p])[0])

    def test_a_failure_in_between(self):
        """Another image after one that was given up in the middle, with a block's copy under way."""
        px = np.random.default_rng(0).integers(0, 256, (256, 320, 3)).astype(np.uint8)
        want, calls = self.encoder.encode([px])[0], []

        def between():
            calls.append(1)
            if len(calls) == 5:
                raise MemoryError("no")
        self.assertRaises(MemoryError, self.encoder.encode, [px, px], between)
        np.testing.assert_array_equal(self.encoder.encode([px])[0], want)

    @unittest.skipUnless(os.path.exists(GOLDEN), "no HF embeddings (bench/qwen4_vision_golden.py)")
    def test_as_transformers(self):
        g, n = np.load(GOLDEN), 0
        while f"pixels{n}" in g:
            want, calls = g[f"embeds{n}"], []
            got = self.encoder.forward([g[f"pixels{n}"]], between=lambda: calls.append(1))[0].numpy()
            self.assertEqual(got.shape, want.shape)
            c, rounding = cosines(got, want), cosines(g[f"bf16{n}"], want)
            print(f"\n  {g[f'pixels{n}'].shape[:2]}: cosine min {c.min():.5f} median {np.median(c):.5f} "
                  f"(HF in bf16: {rounding.min():.5f} {np.median(rounding):.5f})", end="")
            self.assertGreater(np.median(c), 0.999)
            self.assertGreater(c.min(), min(0.99, rounding.min() - 0.01))
            self.assertEqual(len(calls), len(self.encoder.blocks) - 1)
            n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
