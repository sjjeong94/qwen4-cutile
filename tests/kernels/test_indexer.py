"""Qwen4 indexer kernels against the reference's rules (Qwen4Reference.select), on random data."""
import unittest
from unittest import mock

import numpy as np

from qwen4_cutile.kernels import indexer
from qwen4_cutile.model.mrope import ImageSpan, RopePositions
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

rng = np.random.default_rng(0)
Hi, Di, RD, G, BS = 4, 128, 64, 4, 64


def up(x, dtype="bf16"):
    return DT.from_numpy(np.ascontiguousarray(x), dtype)


def rms(x, w, eps=1e-6):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * (1 + w)


def rope(x, pos, invf):
    """pos: [T, 3] rotary positions (t, h, w); frequency i turns by h (i = 1, 4, .. 31), w (i = 2, 5, .. 29) or t."""
    part = np.array([1 if i % 3 == 1 and i < 33 else 2 if i % 3 == 2 and i < 30 else 0 for i in range(RD // 2)])
    ang = np.asarray(pos, np.float64)[:, part] * invf[None, :]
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
        self.store_and_select([])

    def test_store_and_select_with_images(self):
        """Images that begin and end within groups, one of them across two steps."""
        self.store_and_select([ImageSpan(33, 9, 13, b""), ImageSpan(230, 21, 6, b"")])

    def store_and_select(self, images):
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
        pos = RopePositions(images).at(np.arange(S)).astype(np.int32)
        first = pos[np.arange(S) // G * G]
        slots = (blocks[np.arange(S) // BS] * BS + np.arange(S) % BS).astype(np.int32)
        for a in range(0, S, 250):                  # three steps: groups complete across steps
            b = min(a + 250, S)
            indexer.store_keys(up(iqk[a:b]), *[up(p[a:b], "i32") for p in (pos, first, slots)], up(qw), up(kw),
                               up(invf.astype(np.float32), "f32"), qi[a:b], raw, kg, 1e-6, Hi, Di, RD, b - a)
        # queries and group keys: as the reference computes them (from bf16-rounded inputs)
        bf = lambda x: DT.from_numpy(x.astype(np.float32), "bf16").numpy().astype(np.float64)
        x = bf(iqk)
        q_ref = rope(rms(x[:, : Hi * Di].reshape(S, Hi, Di), qw), pos, invf)
        ng = S // G
        kg_ref = rope(rms(x[: ng * G, Hi * Di:].reshape(ng, G, Di).mean(1), kw), pos[: ng * G : G], invf)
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

    def test_selection_is_exact(self):
        """_indexer_select alone, against a stable sort: spread-out scores, ties at the threshold (few or more
        than CAP), outliers, tiny scores; row widths that are not a multiple of BC."""
        n, budget, CAP = 48, 512, 1024
        for NG in (768, 2048, 5376):
            u = rng.random((n, NG)).astype(np.float32)
            cases = {"uniform": u, "wide": np.exp(12 * u), "4 values": np.floor(4 * u), "zero": 0 * u,
                     "mostly zero": np.where(rng.random((n, NG)) < 0.03, u, 0), "tiny": 1e-30 * u,
                     "outliers": np.where(rng.random((n, NG)) < 1e-3, 1e20, u)}
            pos = NG * G - 1 - 5 * np.arange(n)
            pos[-4:] = (budget * G - 1, budget * G + 3, 100, 0)     # nothing to select, one group too many
            complete = (pos + 1) // G
            tok = up(np.stack([0 * pos, pos], 1).astype(np.int32), "i32")
            for name, sc in cases.items():
                sc = np.where(np.arange(NG) < complete[:, None], sc, -1).astype(np.float32)
                mask, lst, cnt = DT.zeros((n, NG), "u8"), DT.zeros((n, budget), "i32"), DT.zeros((n,), "i32")
                dev.launch(indexer._indexer_select, n, up(sc, "f32"), tok, mask, lst, cnt, DT.empty((n, CAP), "i32"),
                           budget, 0, 0, NG, 1024, G, CAP, 8)
                mask, lst, cnt = mask.numpy(), lst.numpy(), cnt.numpy()
                for r in range(n):
                    c = complete[r]
                    best = np.sort(np.argsort(-sc[r, :c], kind="stable")[:budget])
                    want = np.arange(NG) >= c
                    want[best] = True
                    np.testing.assert_array_equal(mask[r] > 0, want, (NG, name, r))
                    self.assertEqual(cnt[r], len(best))
                    np.testing.assert_array_equal(lst[r, : cnt[r]], best, (NG, name, r))

    def test_parts_select_the_same(self):
        """A step of two prefills and three decode tokens, in parts of few rows or in one."""
        from qwen4_cutile.model import batch
        nblk = 48
        seqs = [batch.SeqInput([1] * 100, 2500, 0, list(range(41))), batch.SeqInput([1], 2900, 1, list(range(46))),
                batch.SeqInput([1] * 45, 2100, 2, list(range(34))),
                batch.SeqInput([1, 1], 2700, 3, list(range(43)), decode=True)]
        kg = up(rng.standard_normal((nblk, BS // G, Di)).astype(np.float32))
        got = []
        for rows in (1024, 64, 32):
            with mock.patch.object(batch, "select_rows", lambda groups: (4096, rows)):
                b = batch.ForwardBatch(seqs, BS)
            self.assertEqual(sum(p[1] for m in b.mask_parts for p in m[4]), 148)
            self.assertLessEqual(max(p[1] for m in b.mask_parts for p in m[4]), rows)
            if not got:
                qi = up(rng.standard_normal((b.padded_tokens, Hi, Di)).astype(np.float32))
            out = indexer.select(qi, kg, b.block_tables, b.tok_seq, 148, 512, Di, prefill_tiles=b.prefill_tiles,
                                 n_tiles=b.num_prefill_tiles, decode_info=b.decode_info, n_decode=b.num_decode,
                                 parts=[p for m in b.mask_parts for p in m[4]])
            got.append([x.numpy()[:148] for x in out])
        self.assertTrue((got[0][2] == 512).all())
        for other in got[1:]:
            for a, b in zip(got[0], other):
                np.testing.assert_array_equal(a, b)

    def test_prefill_mask_over_many_keys(self):
        """Every (query, group) flag counts once: values that are one-hot in the group's number mod D show
        which groups each query saw."""
        from qwen4_cutile.kernels import attention
        H, Hkv, D, n, start = 8, 2, 256, 77, 4096
        S = start + n
        nblk = 80
        NG = nblk * BS // G
        v = np.zeros((nblk, Hkv, BS, D), np.float32)
        p = np.arange(nblk * BS)
        v[p // BS, :, p % BS, p // G % D] = 1
        mask = (rng.random((n + 3, NG)) < 0.1).astype(np.uint8)
        seen = np.repeat(mask[:n], G, 1).astype(bool) & (p <= start + np.arange(n)[:, None])
        want = np.stack([np.bincount(p[seen[t]] // G % D, minlength=D) / seen[t].sum() for t in range(n)])
        bt = np.zeros((16, nblk), np.int32)
        bt[0] = np.arange(nblk)
        tiles = np.array([(0, o, min(32, n - o), start + o) for o in range(0, n, 32)], np.int32)
        args = (DT.zeros((n + 3, H, D), "bf16"), DT.zeros(v.shape, "bf16"), up(v), None)
        out = DT.zeros((n + 3, H, D), "bf16")
        attention.attention_prefill_sparse(*args, out, up(bt, "i32"), up(tiles, "i32"), 1.0, up(mask, "u8"), len(tiles), NG)
        self.assertLess(np.abs(out.numpy()[:n] - want[:, None]).max(), 5e-4)    # one wrong key: 2e-3

    def test_shared_keys(self):
        """The keys that 4 queries see together, for tiles of two sequences, some with fewer than 32 or 4 queries."""
        from qwen4_cutile.kernels import attention
        SQ, nblk = attention.SQ, 72
        NG = nblk * BS // G
        tiles, row = [], 5                             # (sequence, first row, rows, first position)
        for seq, start, n in ((0, 4090, 70), (2, 4001, 33), (2, 100, 2), (0, 0, 7)):
            tiles += [(seq, row + o, min(32, n - o), start + o) for o in range(0, n, 32)]
            row += n
        bt = rng.integers(0, 5000, (16, nblk)).astype(np.int32)
        mask = np.zeros((row + 11, NG), np.uint8)
        for seq, q0, n, pos in tiles:
            for i in range(n):
                near = rng.integers(0, (pos + i) // G + 1, 300)       # clustered, as real selections are, and others
                mask[q0 + i, np.unique(np.concatenate([near[:20], near[0] // 2 + np.arange(30)]))] = 1
                mask[q0 + i, (pos + i + 1) // G :] = 1
        mask[row:] = 1                                 # rows of no query
        for t0, m0 in ((0, 0), (2, 40)):
            nt, cap = len(tiles) - t0, SQ * 64
            n = nt * (32 // SQ)
            at, sees = DT.zeros((n, cap), "i32"), DT.zeros((n, cap), "i32")
            cnt = DT.zeros((n,), "i32")
            dev.launch(attention._shared_keys, n, up(mask[m0:], "u8"), up(bt, "i32"), up(np.array(tiles, np.int32), "i32"),
                       at, sees, cnt, t0, m0, 32, SQ, BS, G, 1024)
            at, sees, cnt = at.numpy(), sees.numpy(), cnt.numpy()
            for b in range(n):
                seq, q0, qlen, pos = tiles[t0 + b // (32 // SQ)]
                first = b % (32 // SQ) * SQ
                want = {}                              # group -> bits
                for i in range(first, min(qlen, first + SQ)):
                    for p in range(pos + i + 1):
                        if mask[q0 + i, p // G]:
                            want[p // G] = want.get(p // G, 0) | 1 << ((i - first) * G + p % G)
                groups = sorted(want)
                self.assertEqual(cnt[b], len(groups))
                R = BS // G
                self.assertEqual(at[b, : cnt[b]].tolist(), [bt[seq, g // R] * R + g % R for g in groups])
                self.assertEqual(sees[b, : cnt[b]].tolist(), [want[g] for g in groups])

    def test_sparse_attention(self):
        """Prefill and decode attention with a random group mask, and prefill over all keys, against numpy. The cache blocks
        that are not the sequence's hold infinite numbers, as the experts in free blocks can: 0 * inf would be NaN."""
        from qwen4_cutile.kernels import attention
        H, Hkv, D, S = 16, 2, 256, 300
        blocks = rng.permutation(np.arange(1, 16))[: -(-S // BS)]      # (the rest of the block table says 0)
        q = rng.standard_normal((S, H, D)).astype(np.float32)
        k = rng.standard_normal((S, Hkv, D)).astype(np.float32)
        v = rng.standard_normal((S, Hkv, D)).astype(np.float32)
        kc, vc = np.full((16, Hkv, BS, D), np.inf, np.float32), np.full((16, Hkv, BS, D), np.inf, np.float32)
        kc[blocks] = vc[blocks] = 0
        for p in range(S):
            kc[blocks[p // BS], :, p % BS], vc[blocks[p // BS], :, p % BS] = k[p], v[p]
        NG = 16 * BS // G
        mask = (rng.random((S, NG)) < 0.3).astype(np.uint8)
        for p in range(S):
            mask[p, p // G:] = 1    # own group on, as the indexer does
        bf = lambda x: DT.from_numpy(x, "bf16").numpy().astype(np.float64)
        qb, kb, vb = bf(q), bf(k), bf(v)
        want, full = np.zeros((S, H, D)), np.zeros((S, H, D))
        for p in range(S):
            for out, sel in ((want, np.nonzero(mask[p, np.arange(p + 1) // G])[0]), (full, np.arange(p + 1))):
                for h in range(H):
                    sc = kb[sel, h // (H // Hkv)] @ qb[p, h] / np.sqrt(D)
                    w = np.exp(sc - sc.max())
                    out[p, h] = (w / w.sum()) @ vb[sel, h // (H // Hkv)]
        bt = np.zeros((16, 16), np.int32)
        bt[0, : len(blocks)] = blocks
        args = (up(q), up(kc), up(vc), None)
        tiles = np.array([(0, o, min(32, S - o), o) for o in range(0, S, 32)], np.int32)
        for sparse in (False, True):
            out = DT.zeros((S + 4, H, D), "bf16")   # padded like a batch
            if sparse:                              # in two parts, as past 128K tokens: the second mask starts at row 128
                for t0, nt, row0 in ((0, 4, 0), (4, len(tiles) - 4, 128)):
                    attention.attention_prefill_sparse(*args, out, up(bt, "i32"), up(tiles, "i32"), D ** -0.5,
                                                       up(mask[row0:], "u8"), nt, NG, tile0=t0, mask_row0=row0)
            else:
                attention.attention_prefill(*args, out, up(bt, "i32"), up(tiles, "i32"), D ** -0.5)
            got = out.numpy().astype(np.float64)
            self.assertLess(np.abs(got[:S] - (want if sparse else full)).max(), 0.03, sparse)
            self.assertFalse(got[S:].any())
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
