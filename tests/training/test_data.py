"""Training data on disk and the batches made of it; what keeps prompts apart. Host only."""

import subprocess
import sys
import tempfile
import unittest

import numpy as np

from qwen4_cutile.training.collect import BROKEN, Filter
from qwen4_cutile.training.data import TOP, Dataset, Writer, likely

H = 16


def sample(rng, n):
    lp = np.sort(np.log(rng.dirichlet(np.ones(TOP), n)), 1)[:, ::-1]
    return {"tokens": rng.integers(1, 1000, n), "context": rng.integers(1, 30000, (n, H)), "top_ids": rng.integers(1000, size=(n, TOP)),
            "top_lp": lp}


class DataTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        rng, self.raw = np.random.default_rng(0), []
        w = Writer(self.tmp.name, H)
        for k, (n, prompt, known) in enumerate(((300, 20, 299), (90, 30, 86), (40, 30, 39))):
            self.raw.append(sample(rng, n))
            w.add(f"prompt {k}", prompt, known, **self.raw[-1])
        w.close()

    def test_batches(self):
        """Every position once; each block has its text, its teacher and the context of the window before it."""
        d, seen = Dataset(self.tmp.name, H, window=64), set()
        blocks = 8
        for b in d.batches([0, 1, 2], blocks, np.random.default_rng(1)):
            self.assertEqual(len(b.context) % 64, 0)
            for (lo, hi), pos, tokens, ids, p in zip(b.spans, b.starts, b.tokens, b.top_ids, b.top_p):
                i = next(i for i, r in enumerate(self.raw) if pos < len(r["tokens"]) and (r["tokens"][pos : pos + 8] == tokens[: len(r["tokens"]) - pos]).all()
                         and (r["context"][pos - 1] == b.context[hi - 1]).all())
                raw, n = self.raw[i], len(self.raw[i]["tokens"])
                seen.add((i, int(pos)))
                self.assertGreaterEqual(hi - lo, min(pos, 64))
                np.testing.assert_array_equal(b.positions[lo:hi], np.arange(pos - (hi - lo), pos))
                np.testing.assert_array_equal(b.context[lo:hi], raw["context"][pos - (hi - lo) : pos])
                there = min(8, n - pos)
                np.testing.assert_array_equal(ids[:there], raw["top_ids"][pos : pos + there])
                np.testing.assert_allclose(p[:there], likely(raw["top_lp"][pos : pos + there]), atol=1e-6)
                self.assertEqual(p[there:].sum(), 0)
        every = {(i, p) for i in range(3) for p in d.anchors(i)}
        self.assertEqual([d.anchors(i).stop - 1 for i in range(3)], [298, 86, 38])      # a token to propose, a context before
        self.assertLessEqual(seen, every)
        self.assertEqual(len(seen), len(every) // blocks * blocks)

    def test_goes_on(self):
        """What a sample cut short left behind is dropped."""
        with open(f"{self.tmp.name}/tokens.bin", "ab") as f:
            f.write(b"12345")
        w, new = Writer(self.tmp.name, H), sample(np.random.default_rng(3), 50)
        w.add("prompt 3", 10, 49, **new)
        w.close()
        d = Dataset(self.tmp.name, H, 64)
        np.testing.assert_array_equal(d.x["tokens"][-50:], new["tokens"])
        np.testing.assert_array_equal(d.x["context"][-50:], new["context"])

    def test_likely(self):
        p = likely(np.log(np.array([[0.5, 0.3, 0.16, 0.04] + [1e-9] * (TOP - 4)])))[0]
        np.testing.assert_allclose(p[:4], np.array([0.5, 0.3, 0.16, 0]) / 0.96, atol=1e-5)

    def test_prompts(self):
        new = Filter(["재택근무의 장단점을 비교해줘."])
        self.assertFalse(new("재택근무의 장단점을 비교해 주세요!"))
        self.assertTrue(new("김치를 맛있게 담그는 법을 알려줘"))
        self.assertFalse(new("김치를 맛있게 담그는 법을 알려줘."))
        self.assertTrue(BROKEN.search("직원이 울Were버렸어"))
        self.assertFalse(BROKEN.search("AI는 무엇이고 Python은 어떻게 배워?"))

    def test_serving_is_apart(self):
        """The server does not load any of the training code."""
        code = "import sys, qwen4_cutile.server.__main__; assert not [m for m in sys.modules if 'training' in m and 'qwen4' in m]"
        subprocess.run([sys.executable, "-c", code], check=True)


if __name__ == "__main__":
    unittest.main()
