"""Qwen4 indexer kernels against the reference's rules (Qwen4Reference.select), on random data."""
import unittest
from unittest import mock

import numpy as np

from qwen4_cutile.kernels import indexer
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

rng = np.random.default_rng(0)
Hi, Di, RD, G, BS = 4, 128, 64, 4, 64


def up(x, dtype="bf16"):
    return DT.from_numpy(np.ascontiguousarray(x), dtype)


def rms(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * (1 + w)


def rope(x, pos, invf):
    ang = np.asarray(pos, np.float64)[:, None] * invf[None, :]
    c, s = np.cos(np.concatenate([ang, ang], -1)), np.sin(np.concatenate([ang, ang], -1))
    xr, rest = x[..., :RD], x[..., RD:]
    rot = np.concatenate([-xr[..., RD // 2:], xr[..., : RD // 2]], -1)
    if x.ndim == 3:
        c, s = c[:, None], s[:, None]
    return np.concatenate([xr * c + rot * s, rest], -1)


class IndexerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev.init()

    def test_store_and_select(self):
        """One sequence of S positions in shuffled cache blocks: keys stored step by step, then the
        last `n` queries select with a small budget (so the top-k path runs) and with a large one."""
        S, n = 700, 5
        nblk = -(-S // BS)
        blocks = rng.permutation(32)[:16]          # block table width 16 (as ForwardBatch pads)
        invf = 1.0 / (1e7 ** (np.arange(0, RD, 2) / RD))
        qw, kw = rng.standard_normal(Di) * 0.1, rng.standard_normal(Di) * 0.1
        iqk = rng.standard_normal((S, Hi * Di + Di)).astype(np.float32)
        raw = DT.zeros((32, BS, Di), "bf16")
        kg = DT.zeros((32, BS // G, Di), "bf16")
        qi = DT.empty((S, Hi, Di), "bf16")
        pos = np.stack([np.arange(S)] * 3, 1).astype(np.int32)
        slots = (blocks[np.arange(S) // BS] * BS + np.arange(S) % BS).astype(np.int32)
        for a in range(0, S, 250):                  # three steps: groups complete across steps
            b = min(a + 250, S)
            indexer.store_keys(up(iqk[a:b]), up(pos[a:b], "i32"), up(slots[a:b], "i32"), up(qw), up(kw),
                               up(invf.astype(np.float32), "f32"), qi[a:b], raw, kg, 1e-6, Hi, Di, RD, b - a)
        # queries and group keys: as the reference computes them (from bf16-rounded inputs)
        bf = lambda x: DT.from_numpy(x.astype(np.float32), "bf16").numpy().astype(np.float64)
        x = bf(iqk)
        q_ref = rope(rms(x[:, : Hi * Di].reshape(S, Hi, Di), qw), np.arange(S), invf)
        ng = S // G
        kg_ref = rope(rms(x[: ng * G, Hi * Di:].reshape(ng, G, Di).mean(1), kw), np.arange(ng) * G, invf)
        q_gpu = qi.numpy().astype(np.float64)
        kgn = kg.numpy().astype(np.float64)
        kg_gpu = np.stack([kgn[blocks[g * G // BS], (g * G % BS) // G] for g in range(ng)])
        self.assertLess(np.abs(q_gpu - q_ref).max(), 0.05)
        self.assertLess(np.abs(kg_gpu - kg_ref).max(), 0.05)

        tok = np.stack([np.zeros(n), np.arange(S - n, S)], 1).astype(np.int32)
        bt = np.zeros((16, 16), np.int32)
        bt[0] = blocks
        qn = up(q_gpu[S - n:].astype(np.float32))
        tiles = up(np.array([(0, 0, n, S - n)], np.int32), "i32")          # as one prefill tile
        di = up(np.array([(j, S - n + j + 1, 0) for j in range(n)], np.int32), "i32")   # as decode rows
        for budget, path in ((40, "prefill"), (40, "decode"), (1000, "prefill"), (1000, "decode")):
            kw = dict(prefill_tiles=tiles, n_tiles=1) if path == "prefill" else dict(decode_info=di, n_decode=n)
            mask, lst, cnt = indexer.select(qn, kg, up(bt, "i32"), up(tok, "i32"), n, budget, Di, **kw)
            mask, lst, cnt = mask.numpy()[:n], lst.numpy()[:n], cnt.numpy()[:n]
            for r, p in enumerate(range(S - n, S)):
                complete = (p + 1) // G
                sc = np.maximum(np.einsum("hd,gd->hg", q_gpu[p], kg_gpu[:complete]), 0).sum(0) / np.sqrt(Di)
                want = np.ones(mask.shape[1], bool)
                if complete > budget:
                    want[:complete] = False
                    want[np.argsort(-sc, kind="stable")[:budget]] = True
                got = mask[r].astype(bool)
                diff = np.nonzero(got != want)[0]
                if len(diff):   # only rounding-level near-ties at the boundary may differ
                    thr = np.sort(sc)[::-1][budget - 1]
                    self.assertLess(np.abs(sc[diff] - thr).max(), 1e-4 * abs(thr), (budget, path, r, diff))
                self.assertEqual(got[:complete].sum(), min(budget, complete))
                self.assertEqual(cnt[r], min(budget, complete))     # the list: the same groups, ascending
                np.testing.assert_array_equal(lst[r, : cnt[r]], np.nonzero(got[:complete])[0])

    def test_compile_select_covers_every_context_length(self):
        """The warm-up launches _indexer_select with the arguments select() uses at each block table width."""
        def variants(f):
            with mock.patch.object(indexer, "launch") as launch:
                f()
            return {(*[(a.shape[1:], a.dtype) for a in c.args[2:7]], *c.args[7:]) for c in launch.call_args_list
                    if c.args[0] is indexer._indexer_select}
        warm = variants(lambda: indexer.compile_select(512, 512))
        self.assertEqual(len(warm), 32)
        qi, gk = DT.empty((16, 4, 128), "bf16"), DT.empty((512, 16, 128), "bf16")
        for nblk in (16, 48, 512):
            used = variants(lambda: indexer.select(qi, gk, DT.zeros((16, nblk), "i32"), DT.zeros((16, 2), "i32"), 1,
                                                   512, 128))
            self.assertLessEqual(used, warm)

    def test_sparse_attention(self):
        """Prefill and decode attention with a random group mask against numpy."""
        from qwen4_cutile.kernels import attention
        H, Hkv, D, S = 16, 2, 256, 300
        blocks = rng.permutation(16)[:16]
        q = rng.standard_normal((S, H, D)).astype(np.float32)
        k = rng.standard_normal((S, Hkv, D)).astype(np.float32)
        v = rng.standard_normal((S, Hkv, D)).astype(np.float32)
        kc, vc = np.zeros((16, Hkv, BS, D), np.float32), np.zeros((16, Hkv, BS, D), np.float32)
        for p in range(S):
            kc[blocks[p // BS], :, p % BS], vc[blocks[p // BS], :, p % BS] = k[p], v[p]
        NG = 16 * BS // G
        mask = (rng.random((S, NG)) < 0.3).astype(np.uint8)
        for p in range(S):
            mask[p, p // G:] = 1    # own group on, as the indexer does
        bf = lambda x: DT.from_numpy(x, "bf16").numpy().astype(np.float64)
        qb, kb, vb = bf(q), bf(k), bf(v)
        want = np.zeros((S, H, D))
        for p in range(S):
            sel = np.nonzero(mask[p, np.arange(p + 1) // G])[0]
            for h in range(H):
                sc = kb[sel, h // (H // Hkv)] @ qb[p, h] / np.sqrt(D)
                w = np.exp(sc - sc.max())
                want[p, h] = (w / w.sum()) @ vb[sel, h // (H // Hkv)]
        bt = np.zeros((16, 16), np.int32)
        bt[0] = blocks
        args = (up(q), up(kc), up(vc), None)
        out = DT.zeros((S + 4, H, D), "bf16")   # padded like a batch
        tiles = np.array([(0, o, min(32, S - o), o) for o in range(0, S, 32)], np.int32)
        attention.attention_prefill(*args, out, up(bt, "i32"), up(tiles, "i32"), D ** -0.5, mask=up(mask, "u8"))
        got = out.numpy()[:S].astype(np.float64)
        self.assertLess(np.abs(got - want).max(), 0.03)
        # decode: the last 16 positions as 16 one-token "sequences" of the same table
        n = 16
        di = np.array([(S - n + j, S - n + j + 1, 0) for j in range(n)], np.int32)
        for splits in ((1, 0), (3, 2)):
            out = DT.zeros((S + 4, H, D), "bf16")
            ws = None
            if splits[0] > 1:
                ws = (DT.empty((n, Hkv, 16, 8), "f32"), DT.empty((n, Hkv, 16, 8), "f32"),
                      DT.empty((n, Hkv, 16, 8, D), "f32"))
            attention.attention_decode(*args, out, up(bt, "i32"), up(di, "i32"), D ** -0.5, splits=splits,
                                       workspace=ws, mask=up(mask, "u8"))
            got = out.numpy()[S - n : S].astype(np.float64)
            self.assertLess(np.abs(got - want[S - n :]).max(), 0.03, splits)
        # decode over the selection as a list (attention_decode_sparse)
        lst = np.zeros((32, 512), np.int32)
        cnt = np.zeros(32, np.int32)
        for j in range(n):
            p = S - n + j
            g = np.nonzero(mask[p, : (p + 1) // G])[0]
            lst[j, : len(g)], cnt[j] = g, len(g)
        out = DT.zeros((S + 4, H, D), "bf16")
        q16 = up(q[S - n :])
        di0 = np.array([(j, S - n + j + 1, 0) for j in range(n)], np.int32)
        attention.attention_decode_sparse(q16, up(kc), up(vc), None, out, up(bt, "i32"), up(di0, "i32"),
                                          up(lst, "i32"), up(cnt, "i32"), D ** -0.5, n)
        got = out.numpy()[:n].astype(np.float64)
        self.assertLess(np.abs(got - want[S - n :]).max(), 0.03)


if __name__ == "__main__":
    unittest.main()
