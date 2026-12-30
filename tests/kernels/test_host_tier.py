"""KV blocks split between the GPU (bf16) and pinned host memory (fp8): every kernel that writes or reads them
gives exactly what it gives with all blocks on the GPU, for values that fp8 represents. The same with NVFP4 in both
places, and NVFP4 against numpy."""
import unittest

import numpy as np

from qwen4_cutile.kernels import attention, indexer
from qwen4_cutile.model.qwen4 import pinned
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

rng = np.random.default_rng(0)
H, Hkv, D, BS, G, Di = 8, 2, 256, 64, 4, 128
NB, NEAR = 48, 20      # blocks, and those on the GPU


def up(x, dtype="bf16"):
    return DT.from_numpy(np.ascontiguousarray(x), dtype)


class HostTierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev.init()

    def host(self, shape, np_dtype, dtype):
        buf, arr, view = pinned(shape, np_dtype, dtype)
        self.addCleanup(buf.close)
        self.addCleanup(dev.sync)
        arr[:] = 0
        return arr, view

    def caches(self, nvfp4):
        """[(keys, values, host)]: all on the GPU, and split."""
        if nvfp4:
            shape = (Hkv, BS, D * 9 // 16)
            near, far = ([DT.zeros((n, *shape), "i8") for _ in range(2)] for n in (NB, NEAR))
            return (*near, None), (*far, tuple(self.host((NB - NEAR, *shape), np.int8, "i8")[1] for _ in range(2)))
        shape = (Hkv, BS, D)
        full = [DT.zeros((NB, *shape), "bf16") for _ in range(2)]
        near = [DT.zeros((NEAR, *shape), "bf16") for _ in range(2)]
        far = [self.host((NB - NEAR, *shape), np.uint8, "u8") for _ in range(2)]
        return (*full, None), (*near, tuple(v for _, v in far))

    def test_all_kernels(self):
        for nvfp4 in (False, True):
            with self.subTest(nvfp4=nvfp4):
                got = self.run_kernels(*self.caches(nvfp4))
                for a, b in zip(*got):
                    self.assertTrue(a.any())
                    np.testing.assert_array_equal(a, b)

    def test_nvfp4(self):
        """What is stored, and that attention over it equals attention over the same values in bf16."""
        full, _ = self.caches(True)
        plain = [DT.zeros((NB, Hkv, BS, D), "bf16") for _ in range(2)]
        qkv, slots, _ = self.run_kernels(full, keep=(full, plain))
        v = qkv.reshape(len(qkv), -1, D)[:, 2 * H + Hkv :]
        g = np.abs(v.reshape(*v.shape[:2], D // 16, 16))
        # e4m3, normal numbers: 4 significant bits, to nearest even
        m, e = np.frexp(np.maximum(g.max(-1, keepdims=True) / np.float32(6), 2**-6))
        s = np.ldexp(np.round(m * 16) / 16, e)
        levels, ties = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]), np.array([.25, .75, 1.25, 1.75, 2.5, 3.5, 5])
        up_at_tie = np.array([0, 1, 0, 1, 0, 1, 0], bool)
        r = (g / s)[..., None]
        code = ((r > ties) | ((r == ties) & up_at_tie)).sum(-1)
        want = np.where(v < 0, -1, 1) * (levels[code] * s).reshape(v.shape)
        got = plain[1].numpy().transpose(0, 2, 1, 3).reshape(-1, Hkv, D)[slots]
        np.testing.assert_array_equal(got, want)

    def decoded(self, a):
        a = a.numpy(raw=True).view(np.uint8)
        c = np.concatenate([a[..., : D // 2] & 15, a[..., : D // 2] >> 4], -1)
        b = a[..., D // 2 :].astype(np.int32)
        s = np.where(b >> 3, (1 + (b & 7) / 8) * 2.0 ** ((b >> 3) - 7), (b & 7) / 8 * 2.0**-6)
        x = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])[c & 7] * np.where(c & 8, -1, 1)
        return (x.reshape(*x.shape[:-1], D // 16, 16) * s[..., None]).reshape(x.shape).astype(np.float32)

    def run_kernels(self, *caches, keep=None):
        """The outputs of every kernel for each of the caches. keep (NVFP4 cache, bf16 arrays): copy the values that the
        first run stored to the bf16 arrays, and compare the attention over them."""
        S = 40 * BS + 13
        blocks = rng.permutation(NB)[: 41]             # near and far blocks interleaved
        bt = np.zeros((16, 48), np.int32)
        bt[0, :41] = blocks
        slots = (blocks[np.arange(S) // BS] * BS + np.arange(S) % BS).astype(np.int32)
        # values k / 8 with |k| < 16 are exact in fp8; no rotation (frequencies 0), RMSNorm undone by the weight
        qkv = (rng.integers(-15, 16, (S, (2 * H + 2 * Hkv) * D)) / 8).astype(np.float32)
        qkv.reshape(S, -1, D)[:, 2 * H : 2 * H + Hkv] = np.where(rng.random((S, Hkv, D)) < 0.5, 1, -1)   # RMS 1
        pos = np.stack([np.arange(S)] * 3, 1).astype(np.int32)
        mask = (rng.random((S, 48 * BS // G)) < 0.15).astype(np.uint8)
        mask[np.arange(S), np.arange(S) // G] = 1
        lst, cnt = np.zeros((16, 512), np.int32), np.zeros(16, np.int32)
        n = 5
        for j in range(n):
            p = S - n + j
            g = np.nonzero(mask[p, : (p + 1) // G])[0][:512]
            lst[j, : len(g)], cnt[j] = g, len(g)
        tiles = up(np.array([(0, o, min(32, S - o), o) for o in range(0, S, 32)], np.int32), "i32")
        di = up(np.array([(j, S - n + j + 1, 0) for j in range(n)], np.int32), "i32")
        got = []
        if keep:
            caches += ((*keep[1], None),)
        q = DT.zeros((S, H, D), "bf16")
        for i, (k, v, host) in enumerate(caches):
            if keep and i:
                for a, b in zip(keep[0], keep[1]):
                    b.copy_from_host(up(self.decoded(a)).numpy(raw=True))
            else:
                attention.qk_norm_rope_store(up(qkv), up(pos, "i32"), up(slots, "i32"), DT.zeros((D,), "bf16"),
                                             DT.zeros((D,), "bf16"), DT.zeros((128,), "f32"), q, k, v, 0.0, H, Hkv, D, 256,
                                             host=host)
            o = DT.zeros((S, H, D), "bf16")
            attention.attention_prefill(q, k, v, None, o, up(bt, "i32"), tiles, D ** -0.5, host=host)
            out = [o.numpy(raw=True)]
            o = DT.zeros((S, H, D), "bf16")
            attention.attention_prefill_sparse(q, k, v, None, o, up(bt, "i32"), tiles, D ** -0.5, up(mask, "u8"),
                                               tiles.shape[0], mask.shape[1], host=host)
            out.append(o.numpy(raw=True))
            last = up(q.numpy()[S - n :].repeat(4, 0)[:16])
            for splits in ((1, 0), (6, 8)):
                ws = [DT.empty((16, Hkv, 16, 4, *x), "f32") for x in ((), (), (D,))]
                o = DT.zeros((16, H, D), "bf16")
                attention.attention_decode(last, k, v, None, o, up(bt, "i32"), di, D ** -0.5, n_decode=n, splits=splits,
                                           workspace=ws, host=host)
                out.append(o.numpy(raw=True))
            o = DT.zeros((16, H, D), "bf16")
            attention.attention_decode_sparse(last, k, v, None, o, up(bt, "i32"), di, up(lst, "i32"), up(cnt, "i32"),
                                              D ** -0.5, n, host=host)
            got.append(out + [o.numpy(raw=True)])
        if keep:
            for a, b in zip(*got):
                self.assertTrue(a.any())
                np.testing.assert_array_equal(a, b)
            return qkv, slots, got
        return got

    def test_group_keys(self):
        S = 700
        blocks = rng.permutation(NB)[: -(-S // BS)]
        slots = (blocks[np.arange(S) // BS] * BS + np.arange(S) % BS).astype(np.int32)
        iqk = rng.standard_normal((S, 5 * Di)).astype(np.float32)
        pos = np.stack([np.arange(S)] * 3, 1).astype(np.int32)
        w, inv = DT.zeros((Di,), "bf16"), DT.zeros((32,), "f32")
        got = []
        for split in (False, True):
            raw = DT.zeros((NEAR if split else NB, BS, Di), "bf16")
            host = self.host((NB - NEAR, BS, Di), np.uint16, "bf16")[1] if split else None
            kg = DT.zeros((NB, BS // G, Di), "bf16")
            for a, b in ((0, 301), (301, S)):          # a group across two steps
                indexer.store_keys(up(iqk[a:b]), *[up(p[a:b], "i32") for p in (pos, pos - pos % G, slots)], w, w, inv,
                                   DT.empty((b - a, 4, Di), "bf16"), raw, kg, 1e-6, 4, Di, 64, b - a, host=host)
            got.append(kg.numpy(raw=True))
        self.assertTrue(got[0].any())
        np.testing.assert_array_equal(*got)


if __name__ == "__main__":
    unittest.main()
