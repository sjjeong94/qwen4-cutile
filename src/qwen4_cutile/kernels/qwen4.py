"""Qwen4-35B-A3B kernels: hyper-connections, PLE gate, MoE routing and int4 expert GEMMs.

Layouts
  x        [T, NS * H] float32   residual: NS = 4 streams of hidden H = 2048 ("hyper-connections")
  hn       [T, NS * H] bf16      grouped RMSNorm of x (groups of H, weight 1 + w)
  d        [T, R + 16] float32   hn @ [mix down | block inject | 0]^T: R = 256 mix logits, then NS
                                 injection logits (padded to 16 columns)
  experts  int4 like gemm.Q4Weight, one pool per projection with a slot per resident expert:
           packed bytes [S * N, K / 2] (expert slot s owns rows s * N ..) and scale pairs [S * K / G / 2, N]
           (slot s owns rows s * K / G ..). gate_up has N = 2 * I (gate rows, then up rows), down N = H.
  moe rows the token rows routed to each expert, gathered into [A, H] with every expert's group
           padded to a multiple of BM rows, so a row tile belongs to one expert; exp [NT] = the expert
           of each row tile, pos [T, k] = row of each (token, choice). The expert GEMMs look the
           expert's GPU slot up in a table on the device and read host memory for one not cached, so
           the host need not see the routing (in decode every expert's tile has a row for each token).
"""

import cuda.tile as ct
import numpy as np

from qwen4_cutile.kernels.gemm import G4, GROUP, Q4Weight, QAct, QWeight, _a8_group, _w8_tile, matmul, q8
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.safetensors_io import f32_to_bf16
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
SPLITK = 16   # matmul_w8_splitk: K splits (hyper-connection down projection: K = 8192 -> 4 groups each)

# _hc_update modes
NONE, INIT, INJECT, ADD = 0, 1, 2, 3


@ct.kernel
def _hc_update(X, Y, INJ, Z1, Z2, W, HN, eps: float, H: ct.Constant[int], NS: ct.Constant[int],
               MODE: ct.Constant[int], NORM: ct.Constant[bool]):
    """INIT: x = y in every stream. INJECT: x[s] += y * inj[s]. ADD: x += z1 + z2 (full width).
    NORM: then hn = grouped rmsnorm(x) * (1 + w). A block has NS of the streams."""
    t = ct.bid(0)
    b = ct.bid(1)
    if MODE == INIT:
        x = ct.broadcast_to(ct.load(Y, (t, 0), shape=(1, H)).astype(ct.float32), (NS, H))
    else:
        x = ct.load(X, (t, b), shape=(1, NS * H)).reshape((NS, H))
        if MODE == INJECT:
            y = ct.load(Y, (t, 0), shape=(1, H)).astype(ct.float32)
            inj = ct.load(INJ, (t, b), shape=(1, NS)).reshape((NS, 1))
            x = x + y * inj
        if MODE == ADD:
            z1 = ct.load(Z1, (t, b), shape=(1, NS * H)).reshape((NS, H))
            z2 = ct.load(Z2, (t, b), shape=(1, NS * H)).reshape((NS, H)).astype(ct.float32)
            x = x + z1 + z2
    if MODE != NONE:
        ct.store(X, (t, b), tile=x.reshape((1, NS * H)))
    if NORM:
        w = ct.load(W, (b,), shape=(NS * H,)).astype(ct.float32).reshape((NS, H))
        inv = ct.rsqrt(ct.sum(x * x, axis=1, keepdims=True) / H + eps)
        ct.store(HN, (t, b), tile=(x * inv * (1.0 + w)).reshape((1, NS * H)).astype(HN.dtype))


def hc_update(x: DeviceTensor, w: DeviceTensor | None, hn: DeviceTensor | None, eps: float, n_tokens: int,
              mode: int = NONE, y: DeviceTensor | None = None, inj: DeviceTensor | None = None,
              z1: DeviceTensor | None = None, z2: DeviceTensor | None = None, NS: int = 4):
    """Update the residual x [T, NS * H] (see _hc_update) and, if w is given, write hn."""
    H = x.shape[1] // NS
    d = x
    S = 1 if n_tokens <= 16 else NS     # streams per block: few tokens give too few blocks (8.2 -> 6.9 us)
    launch(_hc_update, (n_tokens, NS // S), x, y if y is not None else d, inj if inj is not None else d,
           z1 if z1 is not None else d, z2 if z2 is not None else d, w if w is not None else d,
           hn if hn is not None else d, eps, H, S, mode, w is not None)


@ct.kernel
def _hc_act(D, M, INJ, inv_n: float, R: ct.Constant[int], NS: ct.Constant[int], KS: ct.Constant[int],
            COMBINE: ct.Constant[bool]):
    """d = sum of the KS split-K partials D[ks]; m = silu(d[:, :R] / NS); inj = 2 * sigmoid(d[:, R:R + NS] / NS)."""
    t = ct.bid(0)
    d = ct.zeros((1, 1, R), ct.float32)
    for ks in range(KS):
        d = d + ct.load(D, (ks, t, 0), shape=(1, 1, R))
    d = d.reshape((1, R)) * inv_n
    ct.store(M, (t, 0), tile=(d / (1.0 + ct.exp(-d))).astype(M.dtype))
    if COMBINE:
        e = ct.zeros((1, 1, NS), ct.float32)
        for ks in range(KS):
            e = e + ct.load(D, (ks, t, R // NS), shape=(1, 1, NS))
        e = e.reshape((1, NS)) * inv_n
        ct.store(INJ, (t, 0), tile=2.0 / (1.0 + ct.exp(-e)))


def hc_act(d: DeviceTensor, m: DeviceTensor, inj: DeviceTensor | None, n_tokens: int, NS: int = 4):
    """d: [KS, T, R (+ 16)] split-K partials of the down projection (matmul_w8_splitk)."""
    R = m.shape[1]
    launch(_hc_act, n_tokens, d, m, inj if inj is not None else d, 1.0 / NS, R, NS, d.shape[0], inj is not None)


@ct.kernel(occupancy=4)
def _matmul_w8_splitk(X, W, ST, Y, KT: int, BM: ct.Constant[int], BN: ct.Constant[int], KG: ct.Constant[int]):
    """Y[ks] = X[:, K range ks] @ dequantize(W)[:, K range ks]^T: KT tiles of GROUP * KG inputs each."""
    bn = ct.bid(0)
    ks = ct.bid(1)
    bm = ct.bid(2)
    acc = ct.zeros((BM, BN), ct.float32)
    for j in range(KT):
        k = ks * KT + j
        w = _w8_tile(W, ST, k, bn, KG, BN)
        acc = ct.mma(ct.load(X, (bm, k), shape=(BM, GROUP * KG), padding_mode=ZERO), w, acc)
    ct.store(Y, (ks, bm, bn), tile=acc.reshape((1, BM, BN)))


@ct.kernel(occupancy=4)
def _matmul_w4_splitk(X, P, ST, Y, KT: int, BM: ct.Constant[int], BN: ct.Constant[int], G: ct.Constant[int]):
    """_matmul_w8_splitk for an int4 weight: KT byte tiles (2 G inputs each) per split."""
    bn = ct.bid(0)
    ks = ct.bid(1)
    bm = ct.bid(2)
    acc = ct.zeros((BM, BN), ct.float32)
    for j in range(KT):
        t = ks * KT + j
        wlo, whi = _w4(P, ST, t, bn, 2 * t, bn, G, BN)
        acc = ct.mma(ct.load(X, (bm, 2 * t), shape=(BM, G), padding_mode=ZERO), wlo, acc)
        acc = ct.mma(ct.load(X, (bm, 2 * t + 1), shape=(BM, G), padding_mode=ZERO), whi, acc)
    ct.store(Y, (ks, bm, bn), tile=acc.reshape((1, BM, BN)))


def matmul_splitk(x: DeviceTensor, w, ks: int = SPLITK, BN: int = 32) -> DeviceTensor:
    """matmul_w8_splitk for an int8 (QWeight) or int4 (Q4Weight) weight."""
    if isinstance(w, QWeight):
        return matmul_w8_splitk(x, w, ks, BN)
    M, K = x.shape
    N = w.shape[0]
    BM = 16 if M <= 16 else 32
    kt = K // (2 * G4)
    assert kt % ks == 0, (K, ks)
    out = DeviceTensor.empty((ks, M, N), "f32")
    launch(_matmul_w4_splitk, (ct.cdiv(N, BN), ks, ct.cdiv(M, BM)), x, w.p, w.scale, out, kt // ks, BM, BN, G4)
    return out


def matmul_w8_splitk(x: DeviceTensor, w: QWeight, ks: int = SPLITK, BN: int = 32, KG: int = 1) -> DeviceTensor:
    """x [M, K] @ w^T for an int8 weight with few output rows (N) and many inputs (K): the K range is
    split over `ks` blocks per output tile, so enough blocks run. Returns the f32 partials [ks, M, N]
    (summed by the consumer, which keeps the result deterministic). M = 16, N = 272, K = 8192: 5.3 us
    vs 31.5 us for matmul (BN = 16 is several times slower than 32)."""
    M, K = x.shape
    N = w.shape[0]
    BM = 16 if M <= 16 else 32
    kt = K // (GROUP * KG)
    assert kt % ks == 0, (K, ks)
    out = DeviceTensor.empty((ks, M, N), "f32")
    launch(_matmul_w8_splitk, (ct.cdiv(N, BN), ks, ct.cdiv(M, BM)), x, w.q, w.scale, out, kt // ks, BM, BN, KG)
    return out


@ct.kernel
def _hc_mix(U, HN, Out, H: ct.Constant[int], NS: ct.Constant[int], B: ct.Constant[int]):
    """out = mean over streams of sigmoid(u) * hn, B columns per block."""
    t = ct.bid(0)
    b = ct.bid(1)
    y = ct.zeros((1, B), ct.float32)
    for s in range(NS):
        u = ct.load(U, (t, s * (H // B) + b), shape=(1, B)).astype(ct.float32)
        hn = ct.load(HN, (t, s * (H // B) + b), shape=(1, B)).astype(ct.float32)
        y = y + hn / (1.0 + ct.exp(-u))
    ct.store(Out, (t, b), tile=(y * (1.0 / NS)).astype(Out.dtype))


def hc_mix(u: DeviceTensor, hn: DeviceTensor, out: DeviceTensor, n_tokens: int, NS: int = 4):
    H, B = out.shape[1], 512
    launch(_hc_mix, (n_tokens, H // B), u, hn, out, H, NS, B)


@ct.kernel(occupancy=3)
def _matmul_w8_hc_mix(M, W, ST, HN, Out, H: ct.Constant[int], NS: ct.Constant[int], BM: ct.Constant[int],
                      BN: ct.Constant[int]):
    """out = mean over streams of sigmoid(M @ dequantize(W)^T) * hn: a block has BN columns of all streams."""
    b = ct.bid(0)
    bm = ct.bid(1)
    nk = ct.num_tiles(M, 1, shape=(BM, GROUP))
    y = ct.zeros((BM, BN), ct.float32)
    for s in range(NS):
        n = s * (H // BN) + b
        u = ct.zeros((BM, BN), ct.float32)
        for k in range(nk):
            u = ct.mma(ct.load(M, (bm, k), shape=(BM, GROUP), padding_mode=ZERO), _w8_tile(W, ST, k, n, 1, BN), u)
        y = y + ct.load(HN, (bm, n), shape=(BM, BN), padding_mode=ZERO).astype(ct.float32) / (1.0 + ct.exp(-u))
    ct.store(Out, (bm, b), tile=(y * (1.0 / NS)).astype(Out.dtype))


def matmul_hc_mix(m: DeviceTensor, w, hn: DeviceTensor, out: DeviceTensor, n_tokens: int, NS: int = 4):
    """hc_mix of the up projection u = m @ w^T. With up to 16 rows and an int8 weight both are one kernel with
    the same result: 7.8 us vs 12.5."""
    T, H = out.shape
    if T <= 16 and isinstance(w, QWeight):
        launch(_matmul_w8_hc_mix, H // 32, m, w.q, w.scale, hn, out, H, NS, 16, 32)
    else:
        hc_mix(matmul(m, w, DeviceTensor.empty((T, NS * H), "f32")), hn, out, n_tokens, NS)


@ct.kernel
def _ple_gate(KP, VP, HQ, WK, WC, GV, GVN, eps: float, inv_sqrt_h: float, H: ct.Constant[int]):
    """PLE, stream s of token t: key = norm(key_proj), gate = signed sqrt(<key, normed x> / sqrt(H)),
    gv = sigmoid(gate) * value; gvn = norm_conv(gv)."""
    t = ct.bid(0)
    s = ct.bid(1)
    k = ct.load(KP, (t, s), shape=(1, H)).astype(ct.float32)
    wk = ct.load(WK, (s,), shape=(H,)).astype(ct.float32).reshape((1, H))
    k = k * ct.rsqrt(ct.sum(k * k) / H + eps) * (1.0 + wk)
    q = ct.load(HQ, (t, s), shape=(1, H)).astype(ct.float32)
    g = ct.sum(k * q) * inv_sqrt_h
    sgn = ct.where(g > 0.0, 1.0, ct.where(g < 0.0, -1.0, 0.0))
    g = sgn * ct.sqrt(ct.maximum(ct.abs(g), 1e-6))
    gv = ct.load(VP, (t, 0), shape=(1, H)).astype(ct.float32) / (1.0 + ct.exp(-g))
    ct.store(GV, (t, s), tile=gv)
    wc = ct.load(WC, (s,), shape=(H,)).astype(ct.float32).reshape((1, H))
    gvn = gv * ct.rsqrt(ct.sum(gv * gv) / H + eps) * (1.0 + wc)
    ct.store(GVN, (t, s), tile=gvn.astype(GVN.dtype))


def ple_gate(kp, vp, hq, wk, wc, gv, gvn, eps, n_tokens, NS=4):
    H = vp.shape[1]
    launch(_ple_gate, (n_tokens, NS), kp, vp, hq, wk, wc, gv, gvn, eps, H ** -0.5, H)


@ct.kernel(occupancy=4)      # (15 -> 5 ms per 4,096-token chunk)
def _router_topk(L, IDX, WT, E: ct.Constant[int], K: ct.Constant[int]):
    """softmax over the E router logits, top K (first index on ties), weights renormalized."""
    t = ct.bid(0)
    l = ct.load(L, (t, 0), shape=(1, E))
    p = ct.exp(l - ct.max(l, axis=1, keepdims=True))
    p = p / ct.sum(p, axis=1, keepdims=True)
    ar = ct.arange(E, dtype=ct.int32).reshape((1, E))
    kr = ct.arange(K, dtype=ct.int32).reshape((1, K))
    idx = ct.zeros((1, K), ct.int32)
    w = ct.zeros((1, K), ct.float32)
    for k in range(K):
        a = ct.argmax(p, axis=1).astype(ct.int32).reshape((1, 1))
        v = ct.max(p, axis=1).reshape((1, 1))
        idx = ct.where(kr == k, a, idx)
        w = ct.where(kr == k, v, w)
        p = ct.where(ar == a, -1.0, p)
    ct.store(IDX, (t, 0), tile=idx)
    ct.store(WT, (t, 0), tile=w / ct.sum(w, axis=1, keepdims=True))


def router_topk(logits, idx, wt, n_tokens, num_experts):
    launch(_router_topk, n_tokens, logits, idx, wt, num_experts, idx.shape[1])


MSE_STEPS = 13   # expert int4 scale search: clip ratios 1 - 0.025 j, j < MSE_STEPS (down to 0.7)


@ct.function
def _q4_group(w, BR):
    """Nibbles (0..15) and scale of one group [BR, G]: q = clip(round(w / s), -8, 7) with
    s = absmax * r / 8, r the clip ratio with the least squared error (the first on ties)."""
    amax = ct.maximum(ct.max(ct.abs(w), axis=1, keepdims=True), 1e-8)
    best_s = amax / 8.0
    best_e = ct.full((BR, 1), 3.0e38, ct.float32)
    for j in range(MSE_STEPS):
        sc = amax * (1.0 - 0.025 * j) / 8.0
        q = ct.minimum(ct.maximum(ct.floor(w / sc + 0.5), -8.0), 7.0)
        d = w - q * sc
        e = ct.sum(d * d, axis=1, keepdims=True)
        better = e < best_e
        best_s = ct.where(better, sc, best_s)
        best_e = ct.where(better, e, best_e)
    q = ct.minimum(ct.maximum(ct.floor(w / best_s + 0.5), -8.0), 7.0)
    return (q + 8.0).astype(ct.int32), best_s


@ct.kernel
def _quantize_w4_mse(W, P, ST, BR: ct.Constant[int], G: ct.Constant[int]):
    r = ct.bid(0)
    t = ct.bid(1)
    qlo, slo = _q4_group(ct.load(W, (r, 2 * t), shape=(BR, G)).astype(ct.float32), BR)
    qhi, shi = _q4_group(ct.load(W, (r, 2 * t + 1), shape=(BR, G)).astype(ct.float32), BR)
    ct.store(P, (r, t), tile=ct.bitwise_or(qlo, ct.bitwise_lshift(qhi, 4)).astype(ct.uint8))
    ct.store(ST, (2 * t, r), tile=slo.reshape((1, BR)))
    ct.store(ST, (2 * t + 1, r), tile=shi.reshape((1, BR)))


def quantize_w4_mse(w: DeviceTensor) -> Q4Weight:
    """bf16 [N, K] -> Q4Weight (same layout and kernels), scales chosen to minimise each group's
    squared error over all 16 levels (10.4% relative weight error on Qwen4's experts vs 12.1% for
    Q4Weight.quantize's absmax / 7)."""
    N, K = w.shape
    BR = 16
    assert N % BR == 0 and K % (2 * G4) == 0, (N, K)
    p, st = DeviceTensor.empty((N, K // 2), "u8"), DeviceTensor.empty((K // G4, N), "f32")
    launch(_quantize_w4_mse, (N // BR, K // (2 * G4)), w, p, st, BR, G4)
    return Q4Weight(p, st)


@ct.function
def _w4(P, ST, t, nt, srow, sn, G, BN):
    """bf16 weight tiles (G, BN) of the two groups packed in byte tile (t, nt); scales at rows srow,
    srow + 1, column tile sn."""
    b = ct.load(P, (t, nt), shape=(G, BN), order=(1, 0)).astype(ct.int32)
    slo = ct.load(ST, (srow, sn), shape=(1, BN))
    shi = ct.load(ST, (srow + 1, sn), shape=(1, BN))
    wlo = ((ct.bitwise_and(b, 15) - 8).astype(ct.float32) * slo).astype(ct.bfloat16)
    whi = ((ct.bitwise_rshift(b, 4) - 8).astype(ct.float32) * shi).astype(ct.bfloat16)
    return wlo, whi


def pack_scales(st: np.ndarray) -> np.ndarray:
    """f32 scales [..., K / G, N] -> int32 [..., K / G / 2, N]: the bf16 scales of groups 2t (low half) and 2t + 1."""
    b = f32_to_bf16(st).astype(np.uint32)
    return (b[..., 0::2, :] | b[..., 1::2, :] << 16).view(np.int32)


def unpack_scales(s: np.ndarray) -> np.ndarray:
    """pack_scales' inverse (f32 values of the bf16 scales)."""
    u = np.asarray(s).view(np.uint32)
    return np.stack([u << 16, u & 0xFFFF0000], axis=-2).view(np.float32).reshape(*u.shape[:-2], -1, u.shape[-1])


@ct.function
def _w4_pair(b, s):
    """bf16 weight tiles (G, BN) of a byte tile b's two groups. s: their bf16 scales, packed in one word per
    column (low half: low nibbles; ExpertStore, pack_scales). One 32-bit load for two scales: as separate
    bf16 rows they made the expert GEMMs slower than f32 scales."""
    b = b.astype(ct.int32)
    slo = ct.bitcast(ct.bitwise_lshift(s, 16), ct.float32)
    shi = ct.bitcast(ct.bitwise_and(s, -65536), ct.float32)
    wlo = ((ct.bitwise_and(b, 15) - 8).astype(ct.float32) * slo).astype(ct.bfloat16)
    whi = ((ct.bitwise_rshift(b, 4) - 8).astype(ct.float32) * shi).astype(ct.bfloat16)
    return wlo, whi


@ct.function
def _w4_expert(P, ST, t, nt, srow, sn, G, BN):
    """_w4_pair of byte tile (t, nt) and scale tile (srow, sn)."""
    s = ct.load(ST, (srow, sn), shape=(1, BN))
    return _w4_pair(ct.load(P, (t, nt), shape=(G, BN), order=(1, 0)), s)


@ct.function
def _w4_keep(HP, HS, t, nt, srow, sn, P, ST, dt, dsrow, KEEP, G, BN):
    """_w4_expert from host memory (HP, HS); KEEP: the tiles are also stored at byte tile (t, dt) and scale row
    dsrow of the GPU pool (P, ST)."""
    b = ct.load(HP, (t, nt), shape=(G, BN), order=(1, 0))
    s = ct.load(HS, (srow, sn), shape=(1, BN))
    if KEEP:
        if dt >= 0:
            ct.store(P, (t, dt), tile=b, order=(1, 0))
            ct.store(ST, (dsrow, sn), tile=s)
    return _w4_pair(b, s)


@ct.function
def _gate_up_acc(X, P, ST, r, gt, ut, srow0, sg, su, kg, BM, BN, G):
    # scales first: the fastest of the load orders tried
    g = ct.zeros((BM, BN), ct.float32)
    u = ct.zeros((BM, BN), ct.float32)
    for t in range(kg // 2):
        s_g = ct.load(ST, (srow0 + t, sg), shape=(1, BN))
        s_u = ct.load(ST, (srow0 + t, su), shape=(1, BN))
        xlo = ct.load(X, (r, 2 * t), shape=(BM, G))
        xhi = ct.load(X, (r, 2 * t + 1), shape=(BM, G))
        glo, ghi = _w4_pair(ct.load(P, (t, gt), shape=(G, BN), order=(1, 0)), s_g)
        g = ct.mma(xhi, ghi, ct.mma(xlo, glo, g))
        ulo, uhi = _w4_pair(ct.load(P, (t, ut), shape=(G, BN), order=(1, 0)), s_u)
        u = ct.mma(xhi, uhi, ct.mma(xlo, ulo, u))
    return g, u


@ct.function
def _gate_up_tile(X, x, EXP, SLOT, P, ST, HP, HS, DST, Y, I, BM, BN, G, KEEP, bn, ti):
    # x: the row tile of the inputs
    e = ct.load(EXP, (ti,), shape=())
    if e >= 0:
        slot = ct.load(SLOT, (e,), shape=())
        nt_exp = 2 * I // BN
        kg = ct.num_tiles(X, 1, shape=(BM, G))   # groups per row: K / G
        if slot >= 0:
            g, u = _gate_up_acc(X, P, ST, x, slot * nt_exp + bn, slot * nt_exp + bn + I // BN, slot * (kg // 2), bn,
                                I // BN + bn, kg, BM, BN, G)
        else:
            d = -1
            if KEEP:
                d = ct.load(DST, (ti,), shape=())
            dg = ct.where(d >= 0, d * nt_exp + bn, -1)
            du = ct.where(d >= 0, d * nt_exp + bn + I // BN, -1)
            g = ct.zeros((BM, BN), ct.float32)
            u = ct.zeros((BM, BN), ct.float32)
            for t in range(kg // 2):
                xlo = ct.load(X, (x, 2 * t), shape=(BM, G))
                xhi = ct.load(X, (x, 2 * t + 1), shape=(BM, G))
                glo, ghi = _w4_keep(HP, HS, t, e * nt_exp + bn, e * (kg // 2) + t, bn, P, ST, dg, d * (kg // 2) + t,
                                    KEEP, G, BN)
                g = ct.mma(xhi, ghi, ct.mma(xlo, glo, g))
                ulo, uhi = _w4_keep(HP, HS, t, e * nt_exp + bn + I // BN, e * (kg // 2) + t, I // BN + bn, P, ST, du,
                                    d * (kg // 2) + t, KEEP, G, BN)
                u = ct.mma(xhi, uhi, ct.mma(xlo, ulo, u))
        gb = g.astype(ct.bfloat16).astype(ct.float32)
        ub = u.astype(ct.bfloat16).astype(ct.float32)
        ct.store(Y, (ti, bn), tile=(gb / (1.0 + ct.exp(-gb)) * ub).astype(Y.dtype))


@ct.kernel(occupancy=3)
def _moe_gate_up_w4(X, EXP, SLOT, P, ST, HP, HS, DST, Y, I: int, BM: ct.Constant[int], BN: ct.Constant[int],
                    G: ct.Constant[int], KEEP: ct.Constant[bool], SAME: ct.Constant[bool]):
    """Y[row tile ti] = silu(X @ gate^T) * (X @ up^T) with expert EXP[ti]: from the GPU pool (P, ST)
    at slot SLOT[e], or straight from host memory (HP, HS: this layer's experts) if SLOT[e] < 0.
    A tile with EXP[ti] < 0 is unused (moe_align_decode) and skipped. KEEP: an expert read from host
    memory is also stored in GPU slot DST[ti], if that is >= 0 (moe_fill_plan). SAME: every expert gets row tile 0."""
    ti = ct.bid(1)
    if SAME:
        x = 0
    else:
        x = ti
    _gate_up_tile(X, x, EXP, SLOT, P, ST, HP, HS, DST, Y, I, BM, BN, G, KEEP, ct.bid(0), ti)


@ct.kernel(occupancy=2)      # 3: 67 us instead of 46 for the 8 experts of one token, 4: 66, 1: 56
def _moe_gate_up_shared(X, EXP, SLOT, P, ST, HP, HS, DST, Y, WS, SS, YS, n_tiles: int, I: int, BM: ct.Constant[int],
                        BN: ct.Constant[int], G: ct.Constant[int], KEEP: ct.Constant[bool]):
    """_moe_gate_up_w4, and as tile n_tiles the shared expert's (int8 weight WS with scales SS, output YS):
    gemm._matmul_nt_silu_mul_w8. All of them get the same rows. The experts of one token leave most of the GPU idle."""
    bn = ct.bid(0)
    ti = ct.bid(1)
    if ti < n_tiles:
        _gate_up_tile(X, 0, EXP, SLOT, P, ST, HP, HS, DST, Y, I, BM, BN, G, KEEP, bn, ti)
    else:
        g = ct.zeros((BM, BN), ct.float32)
        u = ct.zeros((BM, BN), ct.float32)
        for k in range(ct.num_tiles(X, 1, shape=(BM, GROUP))):
            x = ct.load(X, (0, k), shape=(BM, GROUP))
            g = ct.mma(x, _w8_tile(WS, SS, k, bn, 1, BN), g)
            u = ct.mma(x, _w8_tile(WS, SS, k, I // BN + bn, 1, BN), u)
        gb = g.astype(ct.bfloat16).astype(ct.float32)
        ub = u.astype(ct.bfloat16).astype(ct.float32)
        ct.store(YS, (0, bn), tile=(gb / (1.0 + ct.exp(-gb)) * ub).astype(YS.dtype))


@ct.function
def _down_acc(X, P, ST, r, nt, srow0, bn, kg, BM, BN, G):
    acc = ct.zeros((BM, BN), ct.float32)
    for t in range(kg // 2):
        wlo, whi = _w4_expert(P, ST, t, nt, srow0 + t, bn, G, BN)
        acc = ct.mma(ct.load(X, (r, 2 * t), shape=(BM, G)), wlo, acc)
        acc = ct.mma(ct.load(X, (r, 2 * t + 1), shape=(BM, G)), whi, acc)
    return acc


@ct.function
def _down_tile(X, EXP, SLOT, P, ST, HP, HS, DST, Y, N, BM, BN, G, KEEP, bn, ti):
    e = ct.load(EXP, (ti,), shape=())
    if e >= 0:
        slot = ct.load(SLOT, (e,), shape=())
        kg = ct.num_tiles(X, 1, shape=(BM, G))
        if slot >= 0:
            acc = _down_acc(X, P, ST, ti, slot * (N // BN) + bn, slot * (kg // 2), bn, kg, BM, BN, G)
        else:
            d = -1
            if KEEP:
                d = ct.load(DST, (ti,), shape=())
            dt = ct.where(d >= 0, d * (N // BN) + bn, -1)
            acc = ct.zeros((BM, BN), ct.float32)
            for t in range(kg // 2):
                wlo, whi = _w4_keep(HP, HS, t, e * (N // BN) + bn, e * (kg // 2) + t, bn, P, ST, dt, d * (kg // 2) + t,
                                    KEEP, G, BN)
                acc = ct.mma(ct.load(X, (ti, 2 * t), shape=(BM, G)), wlo, acc)
                acc = ct.mma(ct.load(X, (ti, 2 * t + 1), shape=(BM, G)), whi, acc)
        ct.store(Y, (ti, bn), tile=acc.astype(Y.dtype))


# occupancy 3 and 2 hang the GPU here with KEEP (cuda-tile 1.8.1), also with f32 scales
@ct.kernel(occupancy=4)
def _moe_down_w4(X, EXP, SLOT, P, ST, HP, HS, DST, Y, N: int, BM: ct.Constant[int], BN: ct.Constant[int],
                 G: ct.Constant[int], KEEP: ct.Constant[bool]):
    """Y[row tile ti] = X @ down^T with expert EXP[ti] (GPU slot or host memory, KEEP: as _moe_gate_up_w4)."""
    _down_tile(X, EXP, SLOT, P, ST, HP, HS, DST, Y, N, BM, BN, G, KEEP, ct.bid(0), ct.bid(1))


@ct.kernel(occupancy=4)
def _moe_down_shared(X, EXP, SLOT, P, ST, HP, HS, DST, Y, XS, WS, SS, YS, n_tiles: int, N: int, BM: ct.Constant[int],
                     BN: ct.Constant[int], G: ct.Constant[int], KEEP: ct.Constant[bool]):
    """_moe_down_w4, and as tile n_tiles the shared expert's (see _moe_gate_up_shared)."""
    bn = ct.bid(0)
    ti = ct.bid(1)
    if ti < n_tiles:
        _down_tile(X, EXP, SLOT, P, ST, HP, HS, DST, Y, N, BM, BN, G, KEEP, bn, ti)
    else:
        acc = ct.zeros((BM, BN), ct.float32)
        for k in range(ct.num_tiles(XS, 1, shape=(BM, GROUP))):
            acc = ct.mma(ct.load(XS, (0, k), shape=(BM, GROUP)), _w8_tile(WS, SS, k, bn, 1, BN), acc)
        ct.store(YS, (0, bn), tile=acc.astype(YS.dtype))


@ct.kernel
def _moe_align_decode(IDX, EXP, POS, n_pairs: int, P: ct.Constant[int], K: ct.Constant[int],
                      BM: ct.Constant[int]):
    """Group the (token, choice) pairs of a small step by expert, on the device. Pair i = token i // K's
    choice i % K. Tile g gets the g-th distinct expert in order of first use: EXP[g] (-1 past the last), and has a row for
    each token (BM of them): POS[i] = the pair's row."""
    i = ct.arange(P, dtype=ct.int32)
    valid = i < n_pairs
    idx = ct.where(valid, ct.load(IDX, (0,), shape=(P,)), -1 - i)   # invalid pairs: never equal
    ii, jj = i.reshape((P, 1)), i.reshape((1, P))
    before = jj < ii                                                    # [i, j]: j comes before i
    same = idx.reshape((P, 1)) == idx.reshape((1, P))
    occ = ct.sum(ct.where(same & before, 1, 0), axis=1)                 # earlier pairs of i's expert
    first = valid & (occ == 0)
    j0 = ct.min(ct.where(same, jj, P), axis=1).reshape((P, 1))         # the first pair of i's expert
    group = ct.sum(ct.where((jj < j0) & first.reshape((1, P)), 1, 0), axis=1)   # experts opened before it
    ct.store(POS, (0,), tile=ct.where(valid, group * BM + i // K, 0))
    owner = first.reshape((1, P)) & (group.reshape((1, P)) == ii)       # [g, i]: pair i opens tile g
    exp = ct.sum(ct.where(owner, idx.reshape((1, P)), 0), axis=1)
    ct.store(EXP, (0,), tile=ct.where(ct.sum(ct.where(owner, 1, 0), axis=1) > 0, exp, -1))


def moe_align_decode(idx: DeviceTensor, n_pairs: int, K: int, BM: int = 16):
    """idx [N] expert of each pair (N = padded tokens * K) -> (exp [N] per tile, pos [N] row of each
    pair), both only written for as many pairs as the kernel compares."""
    N = idx.shape[0]
    P = 64 if n_pairs <= 64 < N else N      # every pair with every other: 9.5 us for 128 pairs, 6.3 for up to 64
    exp, pos = DeviceTensor.empty((N,), "i32"), DeviceTensor.empty((N,), "i32")
    launch(_moe_align_decode, 1, idx, exp, pos, n_pairs, P, K, BM)
    return exp, pos


@ct.kernel
def _moe_fill_plan(EXP, SLOT, SPARE, DST, FILL, n_tiles: int, P: ct.Constant[int], R: ct.Constant[int]):
    """Where the expert GEMMs store the experts they read from host memory: the r-th uncached expert (in
    tile order) in spare slot SPARE[r]. DST[ti] = that slot or -1; FILL[r] = the expert stored in spare
    slot r or -1, for the host. Every tile must have an expert of its own (or -1)."""
    i = ct.arange(P, dtype=ct.int32)
    e = ct.load(EXP, (0,), shape=(P,))
    valid = (i < n_tiles) & (e >= 0)
    miss = valid & (ct.gather(SLOT, ct.where(valid, e, 0)) < 0)
    rank = ct.cumsum(ct.where(miss, 1, 0), axis=0) - 1
    spare = ct.gather(SPARE, ct.where(miss & (rank < R), rank, 0))
    dst = ct.where(miss & (rank < R), spare, -1)
    ct.store(DST, (0,), tile=dst)
    r = ct.arange(R, dtype=ct.int32).reshape((R, 1))
    mine = (rank.reshape((1, P)) == r) & (dst.reshape((1, P)) >= 0)
    ct.store(FILL, (0,), tile=ct.sum(ct.where(mine, e.reshape((1, P)) + 1, 0), axis=1) - 1)


def moe_fill_plan(exp, n_tiles, slot, spare, fill):
    """exp [P] expert per tile, slot [E], spare [R] and fill [R] of one layer -> dst [P] for the GEMMs."""
    dst = DeviceTensor.empty(exp.shape, "i32")
    launch(_moe_fill_plan, 1, exp, slot, spare, dst, fill, n_tiles, exp.shape[0], spare.shape[0])
    return dst


# The same GEMMs with int8 activations (gemm.QAct), for prefill: the tensor cores multiply int8 several times
# faster than bf16, and a row tile of many tokens is bound by that and not by reading the weights.
@ct.function
def _a8w4_group(XQ, SX, r, k, w, sw, BM, BN, acc):
    """acc + group k of row tile r times 4-bit weights. w: words of 4 bytes, a weight + 8 in the low half of each; sw:
    their scales [1, BN]. The 8 comes off the products as 8 times the sum of the activations, which is exact in int32."""
    b = ct.pack_to_bytes(ct.bitwise_and(w, 0x0F0F0F0F))      # 4 weights per operation, one by one took 30% longer
    b = ct.transpose(ct.bitcast(b, ct.int8).reshape((BN, G4)))
    x = ct.load(XQ, (r, k), shape=(BM, G4))
    p = ct.mma(x, b, ct.zeros((BM, BN), ct.int32)) - 8 * ct.sum(x.astype(ct.int32), axis=1, keepdims=True)
    return acc + p.astype(ct.float32) * (ct.load(SX, (r, k), shape=(BM, 1)) * sw)


@ct.function
def _a8w4_gemm(XQ, SX, P, ST, r, nt, srow, sn, BM, BN):
    """Row tile r @ one tile of an expert's outputs: rows nt * BN .. of the packed weights as words P [N, K / 8], scale
    pairs from row srow on, column tile sn."""
    acc = ct.zeros((BM, BN), ct.float32)
    for t in range(ct.num_tiles(XQ, 1, shape=(BM, 2 * G4))):
        w = ct.load(P, (nt, t), shape=(BN, G4 // 4))
        s = ct.load(ST, (srow + t, sn), shape=(1, BN))
        acc = _a8w4_group(XQ, SX, r, 2 * t, w, ct.bitcast(ct.bitwise_lshift(s, 16), ct.float32), BM, BN, acc)
        acc = _a8w4_group(XQ, SX, r, 2 * t + 1, ct.bitwise_rshift(w, 4), ct.bitcast(ct.bitwise_and(s, -65536), ct.float32),
                          BM, BN, acc)
    return acc


@ct.kernel(occupancy=2)
def _moe_gate_up_a8w4(XQ, SX, EXP, SLOT, P, ST, HP, HS, YQ, YS, I: int, BM: ct.Constant[int], BN: ct.Constant[int]):
    """_moe_gate_up_w4 with int8 activations in and out (YQ, YS: a column tile is one group). First all of gate, then
    all of up: with both at once in one loop the registers did not suffice (15% slower)."""
    bn = ct.bid(0)
    ti = ct.bid(1)
    e = ct.load(EXP, (ti,), shape=())
    slot = ct.load(SLOT, (e,), shape=())
    up = I // BN
    kt = ct.num_tiles(XQ, 1, shape=(BM, 2 * G4))
    if slot >= 0:
        g = _a8w4_gemm(XQ, SX, P, ST, ti, slot * 2 * up + bn, slot * kt, bn, BM, BN)
        u = _a8w4_gemm(XQ, SX, P, ST, ti, slot * 2 * up + up + bn, slot * kt, up + bn, BM, BN)
    else:
        g = _a8w4_gemm(XQ, SX, HP, HS, ti, e * 2 * up + bn, e * kt, bn, BM, BN)
        u = _a8w4_gemm(XQ, SX, HP, HS, ti, e * 2 * up + up + bn, e * kt, up + bn, BM, BN)
    q, s = q8(g / (1.0 + ct.exp(-g)) * u)
    ct.store(YQ, (ti, bn), tile=q.astype(ct.int8))
    ct.store(YS, (ti, bn), tile=s)


@ct.kernel(occupancy=2)
def _moe_down_a8w4(XQ, SX, EXP, SLOT, P, ST, HP, HS, Y, N: int, BM: ct.Constant[int], BN: ct.Constant[int]):
    bn = ct.bid(0)
    ti = ct.bid(1)
    e = ct.load(EXP, (ti,), shape=())
    slot = ct.load(SLOT, (e,), shape=())
    kt = ct.num_tiles(XQ, 1, shape=(BM, 2 * G4))
    if slot >= 0:
        acc = _a8w4_gemm(XQ, SX, P, ST, ti, slot * (N // BN) + bn, slot * kt, bn, BM, BN)
    else:
        acc = _a8w4_gemm(XQ, SX, HP, HS, ti, e * (N // BN) + bn, e * kt, bn, BM, BN)
    ct.store(Y, (ti, bn), tile=acc.astype(Y.dtype))


# And for decode: the GEMM of gate and up only. Experts are stored on the way (_moe_gate_up_w4), the shared expert is tile
# n_tiles, and all get the same rows (_moe_gate_up_shared).
@ct.function
def _a8w4_keep(XQ, SX, HP, HS, r, nt, srow, sn, P, ST, dt, dsrow, KEEP, BM, BN):
    """_a8w4_gemm from host memory (HP, HS). KEEP: the weights are also stored in the pool (P, ST) as rows dt * BN ..,
    their scales from row dsrow on, if dt >= 0."""
    acc = ct.zeros((BM, BN), ct.float32)
    for t in range(ct.num_tiles(XQ, 1, shape=(BM, 2 * G4))):
        w = ct.load(HP, (nt, t), shape=(BN, G4 // 4))
        s = ct.load(HS, (srow + t, sn), shape=(1, BN))
        if KEEP:
            if dt >= 0:
                ct.store(P, (dt, t), tile=w)
                ct.store(ST, (dsrow + t, sn), tile=s)
        acc = _a8w4_group(XQ, SX, r, 2 * t, w, ct.bitcast(ct.bitwise_lshift(s, 16), ct.float32), BM, BN, acc)
        acc = _a8w4_group(XQ, SX, r, 2 * t + 1, ct.bitwise_rshift(w, 4), ct.bitcast(ct.bitwise_and(s, -65536), ct.float32),
                          BM, BN, acc)
    return acc


@ct.kernel(occupancy=2)     # (3: 49 instead of 29 us)
def _moe_gate_up_a8_decode(XQ, SX, EXP, SLOT, P, ST, HP, HS, DST, Y, WS, SS, YS, n_tiles: int, I: int,
                           BM: ct.Constant[int], BN: ct.Constant[int], KEEP: ct.Constant[bool]):
    bn = ct.bid(0)
    ti = ct.bid(1)
    up = I // BN
    if ti < n_tiles:
        e = ct.load(EXP, (ti,), shape=())
        if e >= 0:
            slot = ct.load(SLOT, (e,), shape=())
            kt = ct.num_tiles(XQ, 1, shape=(BM, 2 * G4))
            if slot >= 0:
                g = _a8w4_gemm(XQ, SX, P, ST, 0, slot * 2 * up + bn, slot * kt, bn, BM, BN)
                u = _a8w4_gemm(XQ, SX, P, ST, 0, slot * 2 * up + up + bn, slot * kt, up + bn, BM, BN)
            else:
                d = -1
                if KEEP:
                    d = ct.load(DST, (ti,), shape=())
                dg = ct.where(d >= 0, d * 2 * up + bn, -1)
                du = ct.where(d >= 0, d * 2 * up + up + bn, -1)
                g = _a8w4_keep(XQ, SX, HP, HS, 0, e * 2 * up + bn, e * kt, bn, P, ST, dg, d * kt, KEEP, BM, BN)
                u = _a8w4_keep(XQ, SX, HP, HS, 0, e * 2 * up + up + bn, e * kt, up + bn, P, ST, du, d * kt, KEEP, BM, BN)
            ct.store(Y, (ti, bn), tile=(g / (1.0 + ct.exp(-g)) * u).astype(Y.dtype))
    else:       # as gemm._matmul_nt_silu_mul_a8
        g = ct.zeros((BM, BN), ct.float32)
        u = ct.zeros((BM, BN), ct.float32)
        for k in range(ct.num_tiles(XQ, 1, shape=(BM, GROUP))):
            g = _a8_group(XQ, SX, WS, SS, 0, bn, k, BM, BN, g)
            u = _a8_group(XQ, SX, WS, SS, 0, up + bn, k, BM, BN, u)
        gb = g.astype(ct.bfloat16).astype(ct.float32)
        ub = u.astype(ct.bfloat16).astype(ct.float32)
        ct.store(YS, (0, bn), tile=(gb / (1.0 + ct.exp(-gb)) * ub).astype(YS.dtype))


def moe_gate_up_a8_decode(x: QAct, exp, n_tiles, slot, pool, host, out, BM, dst=None, shared=None):
    """moe_gate_up of a decode step (same) with int8 activations: x [BM, K] -> out [A, I] bf16. shared: as there. The down GEMM keeps bf16
    activations: with int8 ones it was no faster if gate/up quantized its output, which needs column tiles of a whole group
    (they made that GEMM twice as slow, 61 us), and 50% slower if it did so itself."""
    I, BN = out.shape[1], 64
    w, ys = shared or (None, out)       # (without it nothing reads its weights)
    launch(_moe_gate_up_a8_decode, (I // BN, n_tiles + (shared is not None)), x.q, x.sx, exp, slot, _words(pool[0]), pool[1],
           _words(host[0]), host[1], exp if dst is None else dst, out, w.q if w else x.q, w.scale if w else x.sx, ys,
           n_tiles, I, BM, BN, dst is not None)


def _words(packed: DeviceTensor) -> DeviceTensor:
    """Packed int4 weights u8 [N, K / 2] as words i32 [N, K / 8]."""
    N, B = packed.shape
    return DeviceTensor(packed.buf, packed.ptr, (N, B // 4), (B // 4, 1), "i32")


def moe_gate_up(x_rows, exp, n_tiles, slot, pool, host, out, BM, dst=None, shared=None, same=False):
    """x_rows [A, K] bf16 -> out [A, I] bf16. Row tile ti (BM rows) uses expert exp[ti]; slot [E]:
    its GPU slot or -1. pool = (packed [S * 2I, K / 2] u8, scale pairs [S * K / G4 / 2, 2I] i32) on the GPU,
    host = the same layout for this layer's E experts in host memory (device-readable). dst: also store
    the experts read from there in these slots (moe_fill_plan). x_rows and out may both be QActs instead
    (int8 activations; without dst). same: every tile gets the same rows, x_rows [BM, K]: those of all tokens of a decode
    step. shared (with same): (int8 weight [2I, K], output [BM, I]) of the shared expert, computed in the same launch."""
    A, I = out.shape
    if isinstance(x_rows, QAct):
        assert dst is None
        launch(_moe_gate_up_a8w4, (I // GROUP, n_tiles), x_rows.q, x_rows.sx, exp, slot, _words(pool[0]), pool[1],
               _words(host[0]), host[1], out.q, out.sx, I, BM, GROUP)
        return
    BN = 64
    if shared is not None:
        assert same
        w, ys = shared
        launch(_moe_gate_up_shared, (I // BN, n_tiles + 1), x_rows, exp, slot, *pool, *host, exp if dst is None else dst,
               out, w.q, w.scale, ys, n_tiles, I, BM, BN, G4, dst is not None)
        return
    launch(_moe_gate_up_w4, (I // BN, n_tiles), x_rows, exp, slot, *pool, *host,
           exp if dst is None else dst, out, I, BM, BN, G4, dst is not None, same)


def moe_down(h_rows, exp, n_tiles, slot, pool, host, out, BM, dst=None, shared=None):
    """h_rows [A, I] bf16 or QAct -> out [A, N] bf16 (pools as moe_gate_up, N = H)."""
    A, N = out.shape
    if isinstance(h_rows, QAct):
        assert dst is None
        launch(_moe_down_a8w4, (N // GROUP, n_tiles), h_rows.q, h_rows.sx, exp, slot, _words(pool[0]), pool[1],
               _words(host[0]), host[1], out, N, BM, GROUP)
        return
    BN = 64
    if shared is not None:
        xs, w, ys = shared
        launch(_moe_down_shared, (N // BN, n_tiles + 1), h_rows, exp, slot, *pool, *host, exp if dst is None else dst,
               out, xs, w.q, w.scale, ys, n_tiles, N, BM, BN, G4, dst is not None)
        return
    launch(_moe_down_w4, (N // BN, n_tiles), h_rows, exp, slot, *pool, *host,
           exp if dst is None else dst, out, N, BM, BN, G4, dst is not None)


@ct.kernel
def _moe_combine(EO, POS, WT, YS, L, Out, SG: int, K: ct.Constant[int], BH: ct.Constant[int]):
    """out = sum_k wt[t, k] * eo[pos[t, k]] + sigmoid(l[t, SG]) * ys[t]."""
    t = ct.bid(0)
    c = ct.bid(1)
    acc = ct.zeros((1, BH), ct.float32)
    for k in range(K):
        p = ct.load(POS, (t, k), shape=())
        w = ct.load(WT, (t, k), shape=())
        acc = acc + ct.load(EO, (p, c), shape=(1, BH)).astype(ct.float32) * w
    sg = ct.load(L, (t, SG), shape=())
    acc = acc + ct.load(YS, (t, c), shape=(1, BH)).astype(ct.float32) / (1.0 + ct.exp(-sg))
    ct.store(Out, (t, c), tile=acc.astype(Out.dtype))


def moe_combine(eo, pos, wt, ys, logits, out, n_tokens, shared_gate_col):
    T, H = out.shape
    BH = 1024
    launch(_moe_combine, (n_tokens, ct.cdiv(H, BH)), eo, pos, wt, ys, logits, out, shared_gate_col,
           pos.shape[1], BH)


@ct.kernel
def _moe_combine_update(EO, POS, WT, YS, L, X, INJ, W, HN, eps: float, SG: int, K: ct.Constant[int], H: ct.Constant[int]):
    """_moe_combine, then _hc_update's INJECT and norm for one stream of a token (the sum is made once per
    stream: cheaper than a kernel of its own)."""
    t = ct.bid(0)
    s = ct.bid(1)
    acc = ct.zeros((1, H), ct.float32)
    for k in range(K):
        p = ct.load(POS, (t, k), shape=())
        w = ct.load(WT, (t, k), shape=())
        acc = acc + ct.load(EO, (p, 0), shape=(1, H)).astype(ct.float32) * w
    sg = ct.load(L, (t, SG), shape=())
    acc = acc + ct.load(YS, (t, 0), shape=(1, H)).astype(ct.float32) / (1.0 + ct.exp(-sg))
    y = acc.astype(ct.bfloat16).astype(ct.float32)
    x = ct.load(X, (t, s), shape=(1, H)) + y * ct.load(INJ, (t, s), shape=(1, 1))
    ct.store(X, (t, s), tile=x)
    w = ct.load(W, (s,), shape=(H,)).astype(ct.float32).reshape((1, H))
    inv = ct.rsqrt(ct.sum(x * x, axis=1, keepdims=True) / H + eps)
    ct.store(HN, (t, s), tile=(x * inv * (1.0 + w)).astype(HN.dtype))


def moe_combine_update(eo, pos, wt, ys, logits, x, inj, w, hn, eps, n_tokens, shared_gate_col, NS=4):
    launch(_moe_combine_update, (n_tokens, NS), eo, pos, wt, ys, logits, x, inj, w, hn, eps, shared_gate_col,
           pos.shape[1], x.shape[1] // NS)
