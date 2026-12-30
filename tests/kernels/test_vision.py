"""The vision encoder's kernels against numpy, on random data."""
import math
import unittest

import numpy as np

from qwen4_cutile.kernels import vision as V
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.safetensors_io import f32_to_bf16
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

rng = np.random.default_rng(0)


def bf(x):
    """Rounded to bf16, on the GPU and as numpy."""
    t = DT.from_numpy(np.asarray(x, np.float32), "bf16")
    return t, t.numpy().astype(np.float64)


class VisionKernelsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev.init()

    def close(self, got, want, tol):
        self.assertLess(np.abs(got - want).max() / np.abs(want).max(), tol)

    def test_patches(self):
        """Channels first, in the order of hw; zeros from n on."""
        px = rng.integers(0, 256, (64, 96, 3)).astype(np.uint8)
        hw = rng.permutation(np.stack(np.mgrid[:4, :6], -1).reshape(24, 2)).astype(np.int32)
        got = V.patches(DT.from_numpy(px), DT.from_numpy(np.concatenate([hw, np.zeros((8, 2), np.int32)])), 24, 16)
        want = np.stack([px[r * 16 : r * 16 + 16, c * 16 : c * 16 + 16].transpose(2, 0, 1).reshape(-1) for r, c in hw])
        want = want.astype(np.float32) / 127.5 - 1
        np.testing.assert_array_equal(got.numpy(raw=True), f32_to_bf16(np.concatenate([want, np.zeros((8, 768), np.float32)])))

    def test_positions(self):
        """Bilinear, to the last bit as in numpy: smaller and larger than the table, and with a single row."""
        side, C = 48, 1152
        table, t = bf(rng.standard_normal((side * side, C)))
        t = t.astype(np.float32).reshape(side, side, C)

        def along(k):
            at = np.arange(k, dtype=np.float32) * (side - 1) / max(k - 1, 1)
            lo = at.astype(int)
            return lo, np.minimum(lo + 1, side - 1), at - lo.astype(np.float32)
        for h, w in (48, 48), (2, 128), (30, 14), (1, 6), (90, 64):
            hw = np.stack(np.mgrid[:h, :w], -1).reshape(-1, 2).astype(np.int32)
            (r0, r1, fr), (c0, c1, fc) = ([a[hw[:, d]] for a in along(k)] for d, k in enumerate((h, w)))
            fr, fc = fr[:, None], fc[:, None]
            want = ((t[r0, c0] * (1 - fr) + t[r1, c0] * fr) * (1 - fc) + (t[r0, c1] * (1 - fr) + t[r1, c1] * fr) * fc)
            self.assertEqual(want.dtype, np.float32)
            got = V.positions(table, DT.from_numpy(np.concatenate([hw, np.zeros((4, 2), np.int32)])), h, w, len(hw)).numpy()
            self.assertFalse(got[len(hw):].any())
            np.testing.assert_array_equal(got[: len(hw)], want)

    def test_layernorm(self):
        for N, n in (4, 1152), (37, 1152), (16, 64):
            x = (rng.standard_normal((N, n)) * 3 + 5).astype(np.float32)
            (w, wn), (b, bn) = bf(rng.standard_normal(n)), bf(rng.standard_normal(n))
            want = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-6) * wn + bn
            self.close(V.layernorm(DT.from_numpy(x), w, b).numpy(), want, 0.005)

    def test_linear(self):
        """Sizes that no tile divides, each activation, and a sum with what is there."""
        tanh = lambda y: 0.5 * y * (1 + np.tanh(math.sqrt(2 / math.pi) * (y + 0.044715 * y**3)))
        exact = np.vectorize(lambda y: 0.5 * y * (1 + math.erf(y / math.sqrt(2))))
        for M, N, K in (12, 1152, 768), (100, 4304, 1152), (300, 1152, 4304), (1000, 48, 4608):
            (x, xn), (w, wn), (b, bn) = bf(rng.standard_normal((M, K))), bf(rng.standard_normal((N, K)) / K**0.5), bf(rng.standard_normal(N))
            y = xn @ wn.T + bn
            for act, f in (V.NONE, lambda y: y), (V.GELU_TANH, tanh), (V.GELU, exact):
                self.close(V.linear(x, w, b, act).numpy(), f(y), 0.005)
            before = rng.standard_normal((M, N)).astype(np.float32)
            into = DT.from_numpy(before)
            V.linear(x, w, b, add_to=into)
            self.close(into.numpy(), before + y, 1e-4)

    def test_attention(self):
        H, D = 16, 72
        inv = (1 / 10000.0 ** (np.arange(0, 36, 2) / 36)).astype(np.float32)
        for h, w in (2, 2), (6, 14), (20, 34):
            N = h * w
            hw = rng.permutation(np.stack(np.mgrid[:h, :w], -1).reshape(N, 2))
            qkv, x = bf(rng.standard_normal((N, 3 * H * D)))
            x = x.reshape(N, 3, H, D).transpose(1, 2, 0, 3)          # [q k v, heads, patches, dims]
            ang = np.concatenate([hw[:, :1] * inv, hw[:, 1:] * inv] * 2, 1)
            turn = lambda a: a * np.cos(ang) + np.concatenate([-a[..., 36:], a[..., :36]], -1) * np.sin(ang)
            want = turn(x[0]), turn(x[1]), x[2]
            got = V.split_rope(qkv, DT.from_numpy(hw.astype(np.int32)), DT.from_numpy(inv), H)
            for g, t in zip(got, want):
                self.close(g.numpy()[..., :D], t, 0.005)
                self.assertFalse(g.numpy()[..., D:].any())
            s = want[0] @ want[1].swapaxes(1, 2) / D**0.5
            p = np.exp(s - s.max(-1, keepdims=True))
            o = (p / p.sum(-1, keepdims=True)) @ want[2]
            self.close(V.attention(*got, D, N).numpy(), o.swapaxes(0, 1).reshape(N, H * D), 0.02)
            n = N - 3               # rows of padding at the end are no keys
            p = np.exp(s - s.max(-1, keepdims=True))[:, :n, :n]
            o = (p / p.sum(-1, keepdims=True)) @ want[2][:, :n]
            self.close(V.attention(*got, D, n).numpy()[:n], o.swapaxes(0, 1).reshape(n, H * D), 0.02)


if __name__ == "__main__":
    unittest.main()
