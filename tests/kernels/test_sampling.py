"""Two-stage sampling (kernels/sampling.py sample) vs one block per row (sample_single).
Run: uv run python -m unittest tests.kernels.test_sampling -v"""

import unittest

import numpy as np

from qwen4_cutile.kernels import sampling
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

V = 248320   # Qwen4's vocabulary (61 chunks of 4096, the last one partial)
P = 16


def rows(*cols):
    """Per-row (temperature, top_p, top_k, seed) -> padded device arrays."""
    out = []
    for vals, dt in zip(cols, (np.float32, np.float32, np.int32, np.int32)):
        a = np.zeros(P, dt)
        a[: len(vals)] = vals
        out.append(DT.from_numpy(a))
    return out


class SamplingTest(unittest.TestCase):
    def check(self, logits: np.ndarray, temp, top_p, top_k, seed):
        n = len(temp)
        lg = DT.from_numpy(np.ascontiguousarray(logits, np.float32))
        args = rows(temp, top_p, top_k, seed)
        got, ref = DT.empty((P,), "i32"), DT.empty((P,), "i32")
        sampling.sample(lg, *args, got, n_rows=n)
        sampling.sample_single(lg, *args, ref, n_rows=n)
        np.testing.assert_array_equal(got.numpy()[:n], ref.numpy()[:n])
        return got.numpy()[:n]

    def test_peaked(self):
        """LLM-like logits (a few likely tokens): every filter combination, many seeds."""
        rng = np.random.default_rng(0)
        for trial in range(8):
            lg = rng.standard_normal((P, V)).astype(np.float32) * 2
            hot = rng.integers(0, V, (P, 40))
            for r in range(P):
                lg[r, hot[r]] += rng.uniform(6, 14, 40)
            cfg = [(0.0, 1.0, 0), (0.7, 0.8, 20), (1.0, 0.95, 20), (0.6, 1.0, 1), (1.0, 1.0, 0),
                   (0.7, 0.9, 0), (1.3, 0.5, 32), (0.7, 1.0, 5), (1.0, 0.99, 0), (0.5, 0.95, 64)]
            t, p, k = zip(*cfg)
            self.check(lg[: len(cfg)], t, p, k, [trial * 100 + j for j in range(len(cfg))])

    def test_flat_top_p(self):
        """Top-p alone over a flat distribution keeps thousands of tokens: the full-row fallback."""
        rng = np.random.default_rng(1)
        lg = rng.standard_normal((4, V)).astype(np.float32)
        self.check(lg, [1.0, 0.7, 1.0, 1.0], [0.5, 0.9, 0.95, 0.3], [0, 0, 100, 0], [1, 2, 3, 4])

    def test_clustered(self):
        """The likely tokens all in the first chunk (frequent tokens have low ids)."""
        rng = np.random.default_rng(2)
        lg = rng.standard_normal((6, V)).astype(np.float32)
        lg[:, :60] += rng.uniform(5, 12, (6, 60)).astype(np.float32)
        self.check(lg, [0.7, 1.0, 0.7, 1.0, 0.0, 1.0], [0.8, 0.95, 1.0, 0.9, 1.0, 1.0], [20, 20, 32, 0, 0, 0],
                   [7, 8, 9, 10, 11, 12])

    def test_greedy_ties(self):
        """Greedy returns the lowest token among equal maxima, across chunks too."""
        lg = np.zeros((3, V), np.float32)
        lg[0, [5000, 9000, 200000]] = 7.0
        lg[1, [V - 1]] = 1.0          # in the partial last chunk
        got = self.check(lg, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0, 0, 0], [0, 0, 0])
        self.assertEqual(list(got), [5000, V - 1, 0])

    def test_nan(self):
        """NaN logits are never picked; a row of NaN gives token 0 (always a valid id)."""
        rng = np.random.default_rng(3)
        lg = rng.standard_normal((4, V)).astype(np.float32)
        lg[0] = np.nan
        lg[1, 777] = 50.0
        lg[1, :1000] = np.nan   # 777 too
        lg[1, 4321] = 9.0
        lg[2] = np.nan
        lg[3, ::2] = np.nan
        got = self.check(lg, [0.0, 0.0, 0.7, 0.7], [1.0, 1.0, 0.8, 0.9], [0, 0, 20, 0], [1, 2, 3, 4])
        self.assertEqual(list(got[:3]), [0, 4321, 0])
        self.assertTrue(0 <= got[3] < V and got[3] % 2 == 1)

    def test_distribution(self):
        """Sampling with top-k 3 draws only those 3 tokens, in proportion to softmax(l / T)."""
        lg = np.full((P, V), -20.0, np.float32)
        lg[:, [10, 70000, 248000]] = [2.0, 1.0, 0.0]
        lg[:, 123] = -0.5  # 4th best: cut by top-k
        counts = {}
        for s in range(64):
            for tok in self.check(lg, [1.0] * P, [1.0] * P, [3] * P, list(range(s * P, s * P + P))):
                counts[int(tok)] = counts.get(int(tok), 0) + 1
        self.assertEqual(set(counts), {10, 70000, 248000})
        p = np.exp([2.0, 1.0, 0.0])
        p /= p.sum()
        n = sum(counts.values())
        for tok, q in zip((10, 70000, 248000), p):
            self.assertAlmostEqual(counts[tok] / n, q, delta=0.05)


if __name__ == "__main__":
    unittest.main()
