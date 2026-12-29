"""Qwen4 kernels (kernels/qwen4.py) vs numpy. Run: uv run python -m unittest tests.kernels.test_qwen4_kernels -v"""

import unittest

import numpy as np

from qwen4_cutile.kernels import qwen4 as Q
from qwen4_cutile.kernels.gemm import A8_ROWS, G4, GROUP, Q4Weight, QAct, QWeight, matmul, matmul_silu_mul, quantize_act
from qwen4_cutile.model import qwen4_reference as R
from qwen4_cutile.runtime.safetensors_io import bf16_to_f32, f32_to_bf16
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

rng = np.random.default_rng(0)
H, NS = 2048, 4
EPS = 1e-6


def bf(x):
    return bf16_to_f32(f32_to_bf16(np.asarray(x, np.float32)))


def randn(*shape, scale=1.0):
    return bf(rng.standard_normal(shape).astype(np.float32) * scale)


def fake8(x):
    """x after a round trip through int8 activations (gemm.quantize_act)."""
    g = np.asarray(x, np.float32).reshape(*x.shape[:-1], -1, GROUP)
    m = np.maximum(np.abs(g).max(-1, keepdims=True), 1e-30)
    return (np.clip(np.floor(g * (127 / m) + 0.5), -127, 127) * (m / 127)).reshape(x.shape)


def up(x, dtype="bf16"):
    return DT.from_numpy(np.ascontiguousarray(x), dtype)


class Qwen4KernelTest(unittest.TestCase):
    def assertClose(self, got, ref, tol=1e-2):
        err = np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-6)
        self.assertLess(err, tol, f"rel max err {err:.3e}")

    def test_hc_update(self):
        for T in (5, 20):           # a block per stream, a block per token
            with self.subTest(T=T):
                self.check_hc_update(T)

    def check_hc_update(self, T):
        w = randn(NS * H, scale=0.1)
        y = randn(T, H)
        x = DT.empty((T, NS * H), "f32")
        hn = DT.empty((T, NS * H), "bf16")
        Q.hc_update(x, up(w), hn, EPS, T, Q.INIT, y=up(y))
        ref = np.tile(y, (1, NS))
        self.assertClose(x.numpy(), ref, 1e-6)
        self.assertClose(hn.numpy(), R.rmsnorm(ref, w, EPS, group=H))
        inj = np.zeros((T, 16), np.float32)
        inj[:, :NS] = rng.random((T, NS)) * 2
        y2 = randn(T, H)
        Q.hc_update(x, up(w), hn, EPS, T, Q.INJECT, y=up(y2), inj=up(inj, "f32"))
        ref = R.Qwen4Reference.inject(ref, y2, inj[:, :NS])
        self.assertClose(x.numpy(), ref, 1e-6)
        self.assertClose(hn.numpy(), R.rmsnorm(ref, w, EPS, group=H))
        z1 = rng.standard_normal((T, NS * H)).astype(np.float32)
        z2 = randn(T, NS * H)
        Q.hc_update(x, None, None, EPS, T, Q.ADD, z1=up(z1, "f32"), z2=up(z2))
        self.assertClose(x.numpy(), ref + z1 + z2, 1e-6)

    def test_hc_act_mix(self):
        T, Rk = 3, 256
        d = rng.standard_normal((T, Rk + 16)).astype(np.float32) * 3
        m = DT.empty((T, Rk), "bf16")
        inj = DT.empty((T, 16), "f32")
        Q.hc_act(up(d.reshape(1, T, -1), "f32"), m, inj, T)
        Q.hc_act(up(np.stack([d * 0.5, d * 0.25, d * 0.25]), "f32"), m2 := DT.empty((T, Rk), "bf16"), None, T)
        self.assertClose(m2.numpy(), R.silu(d[:, :Rk] / NS))
        self.assertClose(m.numpy(), R.silu(d[:, :Rk] / NS))
        self.assertClose(inj.numpy()[:, :NS], 2 * R.sigmoid(d[:, Rk:Rk + NS] / NS), 1e-5)
        u = rng.standard_normal((T, NS * H)).astype(np.float32)
        hn = randn(T, NS * H)
        out = DT.empty((T, H), "bf16")
        Q.hc_mix(up(u, "f32"), up(hn), out, T)
        self.assertClose(out.numpy(), (R.sigmoid(u) * hn).reshape(T, NS, H).mean(1))

    def test_matmul_hc_mix(self):
        """The up projection fused with the mix gives the bits of the two kernels."""
        w = QWeight.quantize(up(randn(NS * H, 256, scale=0.1)))
        for T in (1, 5, 16, 20):
            P = -(-T // 16) * 16
            m, hn = up(randn(P, 256)), up(randn(P, NS * H))
            out, ref = DT.empty((P, H), "bf16"), DT.empty((P, H), "bf16")
            Q.matmul_hc_mix(m, w, hn, out, T)
            Q.hc_mix(matmul(m, w, DT.empty((P, NS * H), "f32")), hn, ref, T)
            np.testing.assert_array_equal(out.numpy(raw=True)[:T], ref.numpy(raw=True)[:T])
            u = m.numpy()[:T] @ w.dequantize_host().T
            self.assertClose(out.numpy()[:T], (R.sigmoid(u) * hn.numpy()[:T]).reshape(T, NS, H).mean(1), 2e-2)

    def test_ple_gate(self):
        T = 4
        kp, vp, hq = randn(T, NS * H), randn(T, H), randn(T, NS * H)
        wk, wc = randn(NS * H, scale=0.1), randn(NS * H, scale=0.1)
        gv, gvn = DT.empty((T, NS * H), "f32"), DT.empty((T, NS * H), "bf16")
        Q.ple_gate(up(kp), up(vp), up(hq), up(wk), up(wc), gv, gvn, EPS, T)
        key = R.rmsnorm(kp, wk, EPS, group=H).reshape(T, NS, H)
        g = (key * hq.reshape(T, NS, H)).sum(-1, keepdims=True) / np.sqrt(H)
        g = np.sqrt(np.maximum(np.abs(g), 1e-6)) * np.sign(g)
        ref = (R.sigmoid(g) * vp[:, None, :]).reshape(T, -1)
        self.assertClose(gv.numpy(), ref, 1e-4)
        self.assertClose(gvn.numpy(), R.rmsnorm(ref, wc, EPS, group=H))

    def test_matmul_w8_splitk(self):
        from qwen4_cutile.kernels.gemm import QWeight, matmul
        for M, N, K in ((5, 272, 8192), (40, 256, 8192)):
            w = QWeight.quantize(up(randn(N, K, scale=0.02)))
            x = up(randn(M, K))
            got = Q.matmul_w8_splitk(x, w).numpy().sum(0)
            self.assertClose(got, matmul(x, w, DT.empty((M, N), "f32")).numpy(), 1e-4)   # sum order only

    def test_int4_dense(self):
        """int4 split-K == int4 matmul; fused int4 gate_up + SiLU == matmul + silu * up."""
        from qwen4_cutile.kernels.gemm import matmul, matmul_silu_mul
        for M in (5, 40):
            w = Q.quantize_w4_mse(up(randn(272, 8192, scale=0.02)))
            x = up(randn(M, 8192))
            got = Q.matmul_splitk(x, w).numpy().sum(0)
            self.assertClose(got, matmul(x, w, DT.empty((M, 272), "f32")).numpy(), 1e-4)
            wg = Q.quantize_w4_mse(up(randn(1024, 2048, scale=0.02)))
            xg = up(randn(M, 2048))
            gu = matmul(xg, wg, DT.empty((M, 1024), "f32")).numpy()
            g = gu[:, :512].astype(np.float32)
            ref = g / (1 + np.exp(-g)) * gu[:, 512:]
            self.assertClose(matmul_silu_mul(xg, wg).numpy(), ref, 2e-2)

    def test_w8a8(self):
        """A W8A8 weight quantizes the activations of more than A8_ROWS rows, and only those."""
        w, gu = QWeight.quantize(up(randn(272, H, scale=0.03)), True), QWeight.quantize(up(randn(1024, H, scale=0.03)), True)
        W, GU = w.dequantize_host(), gu.dequantize_host()
        for M in (A8_ROWS, A8_ROWS + 16):
            x = randn(M, H)
            xr = fake8(x) if M > A8_ROWS else x
            out = matmul(up(x), w, DT.empty((M, 272), "f32")).numpy()
            self.assertClose(out, xr @ W.T, 1e-4 if M > A8_ROWS else 1e-2)
            g = xr @ GU.T
            self.assertClose(matmul_silu_mul(up(x), gu).numpy(), R.silu(g[:, :512]) * g[:, 512:], 2e-2)

    def test_moe_align_decode(self):
        """Pairs grouped by expert in order of first use, one BM-row tile each, unused tiles -1."""
        K, BM, T = 8, 16, 16
        for nT in (1, 3, 8, 9, 16):       # (up to 8 tokens are compared among 64 pairs, more among 128)
            idx = np.zeros(T * K, np.int32)
            for t in range(nT):   # distinct experts per token, overlapping across tokens
                idx[t * K : (t + 1) * K] = rng.choice(20, K, replace=False)
            exp, pos = Q.moe_align_decode(up(idx, "i32"), nT * K, K, BM)
            exp, pos = exp.numpy(), pos.numpy()
            uniq = list(dict.fromkeys(idx[: nT * K].tolist()))
            np.testing.assert_array_equal(exp[: len(uniq)], uniq)
            self.assertTrue((exp[len(uniq) : nT * K] == -1).all())
            for i in range(nT * K):
                g, row = divmod(pos[i], BM)
                self.assertEqual((exp[g], row), (idx[i], i // K))
            self.assertEqual(len(set(pos[: nT * K].tolist())), nT * K)

    def test_router_topk(self):
        T, E, K = 6, 256, 8
        L = rng.standard_normal((T, E + 16)).astype(np.float32) * 2
        idx, wt = DT.empty((T, K), "i32"), DT.empty((T, K), "f32")
        Q.router_topk(up(L, "f32"), idx, wt, T, E)
        p = np.exp(L[:, :E] - L[:, :E].max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        top = np.argsort(-p, -1, kind="stable")[:, :K]
        np.testing.assert_array_equal(idx.numpy(), top)
        tw = np.take_along_axis(p, top, -1)
        self.assertClose(wt.numpy(), tw / tw.sum(-1, keepdims=True), 1e-5)

    def test_quantize_w4_mse(self):
        """Same values as the reference's emulation (q4_dequant), and a smaller error than absmax / 7."""
        w = randn(64, 4 * G4, scale=0.05)
        w[:, 5] *= 20
        bits = f32_to_bf16(w)
        q = Q.quantize_w4_mse(DT.from_numpy(bits, "bf16"))
        got = q.dequantize_host()
        ref = R.q4_dequant(bits)
        self.assertLess(np.abs(bf(got) - ref).max(), 1e-6 * np.abs(w).max() + 1e-3 * np.abs(ref - w).max())
        w = bf(np.random.default_rng(1).standard_normal((256, 4 * G4)).astype(np.float32) * 0.05)
        got = Q.quantize_w4_mse(up(w)).dequantize_host()
        plain = Q4Weight.quantize(up(w)).dequantize_host()
        self.assertLess(np.linalg.norm(got - w), 0.92 * np.linalg.norm(plain - w))   # Gaussian: ~0.87

    def test_moe(self):
        """int4 expert GEMMs, experts from GPU slots or (not cached) from pinned host memory, grouped
        rows (prefill, also with int8 activations) and one row tile per (token, choice) (decode), then the
        weighted combine."""
        from qwen4_cutile.model.qwen4 import pinned
        T, K, I, E, S = 5, 8, 512, 12, 6
        def quantize(w):      # bf16 scales, as ExpertStore keeps them
            q = Q.quantize_w4_mse(up(w))
            return Q4Weight(q.p, up(q.scale.numpy(), "bf16"))
        q_gu = [quantize(randn(2 * I, H, scale=0.03)) for _ in range(E)]
        q_dn = [quantize(randn(H, I, scale=0.03)) for _ in range(E)]
        cat = lambda qs, f: np.concatenate([getattr(q, f).numpy() for q in qs])
        pairs = lambda qs: np.concatenate([Q.pack_scales(q.scale.numpy()) for q in qs])
        host = []
        for arr, dt in ((cat(q_gu, "p"), "u8"), (pairs(q_gu), "i32"),
                        (cat(q_dn, "p"), "u8"), (pairs(q_dn), "i32")):
            buf, h, d = pinned(arr.shape, arr.dtype, dt)
            h[:] = arr
            host.append((buf, d))
        slot = np.full(E, -1, np.int32)
        slot[rng.permutation(E)[:S]] = rng.permutation(S)      # S experts cached, in shuffled slots
        inv = {int(s_): e for e, s_ in enumerate(slot) if s_ >= 0}
        pool_gu = (up(np.concatenate([q_gu[inv[s_]].p.numpy() for s_ in range(S)]), "u8"),
                   up(pairs([q_gu[inv[s_]] for s_ in range(S)]), "i32"))
        pool_dn = (up(np.concatenate([q_dn[inv[s_]].p.numpy() for s_ in range(S)]), "u8"),
                   up(pairs([q_dn[inv[s_]] for s_ in range(S)]), "i32"))
        host_gu, host_dn = (host[0][1], host[1][1]), (host[2][1], host[3][1])
        x = randn(T, H)
        idx = np.stack([rng.choice(E, K, replace=False) for _ in range(T)])
        wt = rng.random((T, K)).astype(np.float32)
        ys = randn(T, H)
        L = rng.standard_normal((T, 272)).astype(np.float32)
        refs = {}
        for a8, act, act_down in ((False, bf, bf), (True, fake8, fake8), ("decode", fake8, bf), ("same", bf, bf)):
            ref = refs[a8] = R.sigmoid(L[:, 256:257]) * ys
            for t in range(T):
                for k in range(K):
                    e = idx[t, k]
                    g = act(x[t]) @ q_gu[e].dequantize_host().T
                    ref[t] += wt[t, k] * (act_down(R.silu(g[:I]) * g[I:]) @ q_dn[e].dequantize_host().T)
        layouts = []
        for BM in (16, 32, 64):    # grouped: each expert's rows together, padded to BM
            rows, exp, pos = [], [], np.zeros((T, K), np.int32)
            for e in np.unique(idx):
                r0 = len(rows)
                for t, k in np.argwhere(idx == e):
                    pos[t, k] = len(rows)
                    rows.append(t)
                rows += [0] * (-len(rows) % BM)
                exp += [e] * ((len(rows) - r0) // BM)
            layouts.append((BM, rows, exp, pos, False))
        layouts.append((64, rows, exp, pos, True))
        uniq = np.unique(idx)                # decode: a tile per expert, with a row for each token
        rows, pos = np.tile(np.arange(16) % T, len(uniq)), np.searchsorted(uniq, idx) * 16 + np.arange(T)[:, None]
        layouts += [(16, rows, uniq, pos, "same"), (16, rows, uniq, pos, "decode")]
        for BM, rows, exp, pos, a8 in layouts:
            A = len(rows)
            ex = up(np.concatenate([np.asarray(exp, np.int32), np.zeros(-len(exp) % 16, np.int32)]), "i32")
            sl = up(slot, "i32")
            h1, xr = DT.empty((A, I), "bf16"), up(x[rows])
            eo = DT.empty((A, H), "bf16")
            if a8 in ("same", "decode"):
                if a8 == "same":
                    Q.moe_gate_up(xr[:16], ex, len(exp), sl, pool_gu, host_gu, h1, BM, same=True)
                else:
                    Q.moe_gate_up_a8_decode(quantize_act(xr[:16]), ex, len(exp), sl, pool_gu, host_gu, h1, BM)
                Q.moe_down(h1, ex, len(exp), sl, pool_dn, host_dn, eo, BM)
            else:
                if a8:
                    h1, xr = QAct.empty(A, I), quantize_act(xr)
                Q.moe_gate_up(xr, ex, len(exp), sl, pool_gu, host_gu, h1, BM)
                Q.moe_down(h1, ex, len(exp), sl, pool_dn, host_dn, eo, BM)
            out = DT.empty((T, H), "bf16")
            Q.moe_combine(eo, up(np.asarray(pos, np.int32), "i32"), up(wt, "f32"), up(ys), up(L, "f32"), out, T,
                          256)
            self.assertClose(out.numpy(), refs[a8], 1e-2 if a8 is True else 2e-2)

        # decode, storing the experts read from host memory: slots S .. S + NS - 1 of a larger pool are spare
        NS = 4
        nt, exp0 = 8, idx[0].astype(np.int32)              # one token's 8 experts
        big = lambda t: up(np.concatenate([t.numpy(), np.full((t.shape[0] // S * (NS + 1), t.shape[1]), 7, t.numpy().dtype)]),
                           t.dtype)
        for a8 in (False, True):
            with self.subTest(a8=a8):
                self.check_store(a8, big, pool_gu, pool_dn, host, slot, exp0, x, S, NS)

    def check_store(self, a8, big, pool_gu, pool_dn, host, slot, exp0, x, S, NS):
        nt, I = 8, 512
        host_gu, host_dn = (host[0][1], host[1][1]), (host[2][1], host[3][1])
        pgu, pdn = tuple(big(t) for t in pool_gu), tuple(big(t) for t in pool_dn)
        before = [t.numpy() for t in (*pgu, *pdn)]
        spare = np.array([S + 2, S, -1, S + 3], np.int32)   # an empty entry is skipped
        sl, fill = up(slot, "i32"), DT.empty((NS,), "i32")
        ex = up(np.concatenate([exp0, np.full(8, 99, np.int32)]), "i32")
        xs = up(randn(16, H))
        dst = Q.moe_fill_plan(ex, nt, sl, up(spare, "i32"), fill)
        missing = [int(e) for e in exp0 if slot[e] < 0]
        want = [int(e) if s_ >= 0 else -1 for e, s_ in zip(missing + [-1] * NS, spare)]
        np.testing.assert_array_equal(fill.numpy(), want)
        res = []
        gu, dn = QWeight.quantize(up(randn(2 * I, H, scale=0.03)), a8), QWeight.quantize(up(randn(H, I, scale=0.03)))
        ys = DT.empty((16, H), "bf16")
        for d, shared in ((None, False), (dst, False), (dst, True)):
            eo = DT.empty((nt * 16, H), "bf16")
            h1, hs = DT.empty((nt * 16, I), "bf16"), DT.empty((16, I), "bf16")
            if a8:
                Q.moe_gate_up_a8_decode(quantize_act(xs), ex, nt, sl, pgu, host_gu, h1, 16, d, (gu, hs) if shared else None)
            else:
                Q.moe_gate_up(xs, ex, nt, sl, pgu, host_gu, h1, 16, d, (gu, hs) if shared else None, same=True)
            Q.moe_down(h1, ex, nt, sl, pdn, host_dn, eo, 16, d, (hs, dn, ys) if shared else None)
            res.append(eo.numpy(raw=True))
            np.testing.assert_array_equal(res[-1], res[0])
        # the shared expert in the same launch gives the bits that it does by itself
        np.testing.assert_array_equal(hs.numpy(raw=True), matmul_silu_mul(quantize_act(xs) if a8 else xs, gu).numpy(raw=True))
        if not a8:
            np.testing.assert_array_equal(ys.numpy(raw=True), matmul(hs, dn).numpy(raw=True))
        for t, b, (_, h) in zip((*pgu, *pdn), before, host):
            n, h = t.shape[0] // (S + NS + 1), h.numpy()
            for r, e in enumerate(want):
                if e >= 0:
                    b[spare[r] * n : (spare[r] + 1) * n] = h[e * n : (e + 1) * n]
            np.testing.assert_array_equal(t.numpy(), b)     # those slots hold the experts, the rest is untouched


if __name__ == "__main__":
    unittest.main()
