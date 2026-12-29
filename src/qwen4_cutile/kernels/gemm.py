"""Y[M, N] = X[M, K] @ W[N, K]^T  (bf16 in, f32 accumulate)."""

from dataclasses import dataclass

import cuda.tile as ct

from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
GELU_C = 0.7978845608028654   # sqrt(2 / pi)


@ct.function
def _act_mul(gb, ub, GELU):
    """act(gate) * up in f32: silu (Qwen) or tanh-approximated GELU (Gemma)."""
    if GELU:
        return 0.5 * gb * (1.0 + ct.tanh(GELU_C * (gb + 0.044715 * gb * gb * gb))) * ub
    return gb / (1.0 + ct.exp(-gb)) * ub


@ct.kernel
def _matmul_nt(X, W, Y, BM: ct.Constant[int], BN: ct.Constant[int], BK: ct.Constant[int]):
    bn = ct.bid(0)
    bm = ct.bid(1)
    acc = ct.zeros((BM, BN), ct.float32)
    nk = ct.num_tiles(X, 1, shape=(BM, BK))
    for k in range(nk):
        x = ct.load(X, (bm, k), shape=(BM, BK), padding_mode=ZERO)
        w = ct.load(W, (k, bn), shape=(BK, BN), order=(1, 0), padding_mode=ZERO)
        acc = ct.mma(x, w, acc)
    ct.store(Y, (bm, bn), tile=acc.astype(Y.dtype))


@ct.kernel
def _matmul_nt_silu_mul(X, W, Y, I: int, BM: ct.Constant[int], BN: ct.Constant[int], BK: ct.Constant[int],
                        GELU: ct.Constant[bool]):
    """Y[M, I] = silu(X @ W[:I]^T) * (X @ W[I:]^T): gate/up GEMM with the SwiGLU epilogue fused."""
    bn = ct.bid(0)
    bm = ct.bid(1)
    up = I // BN + bn
    g = ct.zeros((BM, BN), ct.float32)
    u = ct.zeros((BM, BN), ct.float32)
    nk = ct.num_tiles(X, 1, shape=(BM, BK))
    for k in range(nk):
        x = ct.load(X, (bm, k), shape=(BM, BK), padding_mode=ZERO)
        wg = ct.load(W, (k, bn), shape=(BK, BN), order=(1, 0), padding_mode=ZERO)
        wu = ct.load(W, (k, up), shape=(BK, BN), order=(1, 0), padding_mode=ZERO)
        g = ct.mma(x, wg, g)
        u = ct.mma(x, wu, u)
    gb = g.astype(ct.bfloat16).astype(ct.float32)   # match the unfused bf16 round trip
    ub = u.astype(ct.bfloat16).astype(ct.float32)
    ct.store(Y, (bm, bn), tile=_act_mul(gb, ub, GELU).astype(Y.dtype))


def matmul_silu_mul(x: "DeviceTensor | QAct", w_gate_up: "DeviceTensor | QWeight", out: DeviceTensor | None = None,
                    tiles=None, qout: bool = False, gelu: bool = False):
    """out = silu(x @ w_gate_up[:I]^T) * (x @ w_gate_up[I:]^T), I = w_gate_up.shape[0] // 2
    (gelu: tanh-approximated GELU in place of silu).
    x may be a QAct for a W8A8 weight; qout (W8A8 weight only): return out as a QAct instead."""
    M, K = x.shape
    I = w_gate_up.shape[0] // 2
    if isinstance(w_gate_up, QWeight) and w_gate_up.a8 and (M > A8_ROWS or isinstance(x, QAct)):
        a = quantize_act(x)
        BM, BN, G = _a8_tiles(M, fused=True)
        if qout:
            BN = GROUP
            yq = QAct.empty(M, I)
            out = yq.q
        elif out is None:
            out = DeviceTensor.empty((M, I), "bf16")
        assert I % BN == 0
        launch(_matmul_nt_silu_mul_a8, (I // BN * ct.cdiv(M, BM), 1, 1), a.q, a.sx, w_gate_up.q, w_gate_up.scale,
               out, *((yq.q, yq.sx) if qout else (out, out)), I, BM, BN, G, qout, gelu)
        return yq if qout else out
    assert not qout
    if out is None:
        out = DeviceTensor.empty((M, I), "bf16")
    if isinstance(w_gate_up, Q4Weight):
        BM, BN = (16 if M <= 16 else 32), 32
        assert I % BN == 0
        launch(_matmul_nt_silu_mul_w4, (I // BN, ct.cdiv(M, BM)), x, w_gate_up.p, w_gate_up.scale, out, I,
               BM, BN, G4, gelu)
        return out
    if isinstance(w_gate_up, QWeight):
        BM, BN, KG = _w8_tiles(M, I, K, fused=True)
        launch(_matmul_nt_silu_mul_w8, (I // BN, ct.cdiv(M, BM)), x, w_gate_up.q, w_gate_up.scale, out, I,
               BM, BN, KG, gelu)
        return out
    # two accumulators per block: large-M tiles use a narrower BN (sweep: 7% faster than unfused)
    BM, BN, BK = tiles or (_tiles(M, I) if M <= 64 else (128, 64, 64))
    assert I % BN == 0
    launch(_matmul_nt_silu_mul, (I // BN, ct.cdiv(M, BM)), x, w_gate_up, out, I, BM, BN, BK, gelu)
    return out


def _tiles(M, N):
    """Tile config from sweeps on RTX 5060 Ti (36 SMs); see bench/sweep_gemm.py."""
    if M <= 16:
        # N <= 4096 (o_proj, DeltaNet out, down: N = 2560) gives only ~40 blocks with BN = 64 on 36 SMs;
        # BN = 32 measured 5% faster there (bench/sweep_gemm.py, weights not L2-resident)
        return (16, 32, 128) if N <= 4096 else (16, 64, 256)
    if M <= 32:
        return 32, 32, 128
    if M <= 64:
        return (64, 128, 64) if N <= 4096 else (64, 32, 128)
    if M <= 128:
        return 128, 128, 128
    if ct.cdiv(M, 128) * ct.cdiv(N, 128) < 144:  # too few output tiles to fill the GPU
        return 128, 32, 64
    return 128, 128, 64


# int8 weights: symmetric, one scale per output row and group of GROUP consecutive inputs (k). Scales
# are stored transposed, ST [K / GROUP, N] float32, so a K tile reads them as one contiguous row. A
# scale per row alone (no groups) let the logits drift to cosine 0.992 vs the f32 reference over a
# 300-token decode.
GROUP = 128
# One numeric recipe for every M: each group's int8 weights are scaled and rounded to bf16 before the
# mma, so the mma accumulates across K like the bf16 GEMM and the result equals the bf16 GEMM on
# QWeight.dequantize() (bitwise, for the same tiles). Prefix-cached and cold prefills and decode then
# see the same weights. Sweeps (decode and prefill shapes, weights not L2-resident):
# - occupancy 2 with BM <= 64 matched or beat the bf16 GEMM at M = 128 .. 4096, and beat scaling
#   each group's product in f32 after a fresh mma by 10-25% (dequantize-then-bf16 by 5-15%).
# - decode (M <= 16) is bandwidth bound; two groups per K tile (KG = 2) were 2-5% faster. Scaling in
#   f32 after a fresh mma per group was 10% faster on the N = 2560 decode shapes, but its results
#   differ from the prefill path, which broke "speculative output == plain output" (verify at batch
#   16 has M = 32) and made prefix-cache hits diverge from cold prefills.
W8_TILES = None   # (BM, BN, KG) override for sweeps


def _w8_tiles(M, N, K, fused=False):
    """(BM, BN, KG) for the int8 kernels. Plain GEMMs with N <= 4096 (attention / DeltaNet output
    projections, down: N = 2560) have few output tiles and keep BM = 32 up to M = 512 (20-25% faster than
    BM = 64 at M = 64 .. 256; from M = 1024 BM = 64 is 10-20% faster)."""
    if W8_TILES:
        return W8_TILES
    if M <= 16:
        return 16, 64, (2 if K % (2 * GROUP) == 0 else 1)
    if fused:
        return (32 if M <= 32 else 64), 64, 1
    if M <= 32 or (N <= 4096 and M <= 512):
        return 32, 64, 1
    return 64, 128, 1


@ct.function
def _w8_tile(W, ST, k, n, KG, BN):
    """bf16 weight tile (GROUP * KG, BN) of K tile k, output tile n: int8 * per-group scale."""
    w = ct.load(W, (k, n), shape=(GROUP * KG, BN), order=(1, 0), padding_mode=ZERO).astype(ct.float32)
    s = ct.load(ST, (k, n), shape=(KG, BN), padding_mode=ZERO)
    if KG > 1:
        s = ct.reshape(ct.broadcast_to(ct.reshape(s, (KG, 1, BN)), (KG, GROUP, BN)), (KG * GROUP, BN))
    return (w * s).astype(ct.bfloat16)


@ct.kernel(occupancy=2)
def _matmul_nt_w8(X, W, ST, Y, BM: ct.Constant[int], BN: ct.Constant[int], KG: ct.Constant[int]):
    """Y = X @ dequantize(W)^T for an int8 weight W [N, K] with scales ST [K / GROUP, N]."""
    bn = ct.bid(0)
    bm = ct.bid(1)
    acc = ct.zeros((BM, BN), ct.float32)
    nk = ct.num_tiles(X, 1, shape=(BM, GROUP * KG))
    for k in range(nk):
        x = ct.load(X, (bm, k), shape=(BM, GROUP * KG), padding_mode=ZERO)
        acc = ct.mma(x, _w8_tile(W, ST, k, bn, KG, BN), acc)
    ct.store(Y, (bm, bn), tile=acc.astype(Y.dtype))


@ct.kernel(occupancy=2)
def _matmul_nt_silu_mul_w8(X, W, ST, Y, I: int, BM: ct.Constant[int], BN: ct.Constant[int], KG: ct.Constant[int],
                           GELU: ct.Constant[bool]):
    """_matmul_nt_silu_mul with an int8 weight (see _matmul_nt_w8)."""
    bn = ct.bid(0)
    bm = ct.bid(1)
    up = I // BN + bn
    g = ct.zeros((BM, BN), ct.float32)
    u = ct.zeros((BM, BN), ct.float32)
    nk = ct.num_tiles(X, 1, shape=(BM, GROUP * KG))
    for k in range(nk):
        x = ct.load(X, (bm, k), shape=(BM, GROUP * KG), padding_mode=ZERO)
        g = ct.mma(x, _w8_tile(W, ST, k, bn, KG, BN), g)
        u = ct.mma(x, _w8_tile(W, ST, k, up, KG, BN), u)
    gb = g.astype(ct.bfloat16).astype(ct.float32)   # match the unfused bf16 round trip
    ub = u.astype(ct.bfloat16).astype(ct.float32)
    ct.store(Y, (bm, bn), tile=_act_mul(gb, ub, GELU).astype(Y.dtype))


@ct.kernel
def _quantize_groups(W, Q, ST, BR: ct.Constant[int]):
    """Per (row, group): scale = max|w| / 127, q = round(w / scale)."""
    r = ct.bid(0)
    k = ct.bid(1)
    w = ct.load(W, (r, k), shape=(BR, GROUP)).astype(ct.float32)
    scale = ct.maximum(ct.max(ct.abs(w), axis=1, keepdims=True), 1e-8) / 127.0
    q = ct.minimum(ct.maximum(ct.floor(w / scale + 0.5), -127.0), 127.0)
    ct.store(Q, (r, k), tile=q.astype(ct.int8))
    ct.store(ST, (k, r), tile=scale.reshape((1, BR)))


@ct.kernel
def _dequantize_groups(Q, ST, W, BR: ct.Constant[int]):
    r = ct.bid(0)
    k = ct.bid(1)
    q = ct.load(Q, (r, k), shape=(BR, GROUP)).astype(ct.float32)
    s = ct.load(ST, (k, r), shape=(1, BR)).reshape((BR, 1))
    ct.store(W, (r, k), tile=(q * s).astype(W.dtype))


# W8A8: the activations are quantized too, symmetric int8 with a scale per row and group of GROUP
# inputs (the weight's groups), and the GEMM runs on int8 tensor cores (about 3.4x the bf16 rate with
# f32 accumulation on this GPU). Each group's exact int32 product is scaled by (activation scale x
# weight scale) and accumulated in f32 in K order, so a row's result does not depend on the tile
# shape or on the other rows: decode, verify and prefill of any size agree bitwise.
@ct.function
def q8(x):
    """Symmetric int8 of an f32 tile whose last axis is one group: (q as f32, scale = max|x| / 127).
    Every producer of W8A8 activations (quantize_act, the fused norms) uses this, so they agree."""
    amax = ct.maximum(ct.max(ct.abs(x), axis=-1, keepdims=True), 1e-30)
    q = ct.minimum(ct.maximum(ct.floor(x * (127.0 / amax) + 0.5), -127.0), 127.0)
    return q, amax / 127.0


@ct.kernel(occupancy=3)      # (36 -> 29 ms per 4,096-token chunk)
def _quantize_act(X, Q, SX, BR: ct.Constant[int], KG: ct.Constant[int]):
    r = ct.bid(0)
    k = ct.bid(1)
    x = ct.load(X, (r, k), shape=(BR, KG * GROUP), padding_mode=ZERO).astype(ct.float32)
    q, s = q8(x.reshape((BR, KG, GROUP)))
    ct.store(Q, (r, k), tile=q.astype(ct.int8).reshape((BR, KG * GROUP)))
    ct.store(SX, (r, k), tile=s.reshape((BR, KG)))


@dataclass
class QAct:
    """W8A8 activations: int8 [M, K] and float32 scales [M, K / GROUP] (one per row and group)."""
    q: DeviceTensor
    sx: DeviceTensor

    @classmethod
    def empty(cls, M: int, K: int) -> "QAct":
        return cls(DeviceTensor.empty((M, K), "i8"), DeviceTensor.empty((M, K // GROUP), "f32"))

    @property
    def shape(self):
        return self.q.shape

    def __getitem__(self, rows: slice) -> "QAct":
        return QAct(self.q[rows], self.sx[rows])


def quantize_act(x: "DeviceTensor | QAct") -> QAct:
    """x [M, K] bf16 -> QAct (already quantized activations pass through)."""
    if isinstance(x, QAct):
        return x
    M, K = x.shape
    a = QAct.empty(M, K)
    KG = 4 if K % (4 * GROUP) == 0 else 1
    launch(_quantize_act, (ct.cdiv(M, 16), K // (KG * GROUP)), x, a.q, a.sx, 16, KG)
    return a


@ct.function
def _a8_block(M, N, BM, BN, G):
    """Output tile (bm, bn) of a 1D grid in bands of G column tiles, so the G weight tiles a band
    reads stay in L2 while its row tiles go by."""
    pid = ct.bid(0)
    nm = ct.cdiv(M, BM)
    first = pid // (G * nm) * G
    gs = min(ct.cdiv(N, BN) - first, G)
    return (pid % (G * nm)) // gs, first + (pid % (G * nm)) % gs


@ct.function
def _a8_group(XQ, SX, W, ST, bm, bn, k, BM, BN, acc):
    q = ct.load(XQ, (bm, k), shape=(BM, GROUP), padding_mode=ZERO)
    w = ct.load(W, (k, bn), shape=(GROUP, BN), order=(1, 0), padding_mode=ZERO)
    p = ct.mma(q, w, ct.zeros((BM, BN), ct.int32)).astype(ct.float32)
    s = ct.load(SX, (bm, k), shape=(BM, 1), padding_mode=ZERO)
    sw = ct.load(ST, (k, bn), shape=(1, BN), padding_mode=ZERO)
    return acc + p * (s * sw)


@ct.kernel(occupancy=2)
def _matmul_nt_a8(XQ, SX, W, ST, Y, BM: ct.Constant[int], BN: ct.Constant[int], G: ct.Constant[int]):
    bm, bn = _a8_block(XQ.shape[0], Y.shape[1], BM, BN, G)
    acc = ct.zeros((BM, BN), ct.float32)
    for k in range(ct.num_tiles(XQ, 1, shape=(BM, GROUP))):
        acc = _a8_group(XQ, SX, W, ST, bm, bn, k, BM, BN, acc)
    ct.store(Y, (bm, bn), tile=acc.astype(Y.dtype))


@ct.kernel(occupancy=2)
def _matmul_nt_silu_mul_a8(XQ, SX, W, ST, Y, YQ, YS, I: int, BM: ct.Constant[int], BN: ct.Constant[int],
                           G: ct.Constant[int], QOUT: ct.Constant[bool], GELU: ct.Constant[bool]):
    """QOUT: write the output as W8A8 activations (YQ, YS) instead of bf16 Y; needs BN == GROUP, so
    each row of a tile is one group. Quantized from the bf16-rounded value, as quantize_act would."""
    bm, bn = _a8_block(XQ.shape[0], I, BM, BN, G)
    up = I // BN + bn
    g = ct.zeros((BM, BN), ct.float32)
    u = ct.zeros((BM, BN), ct.float32)
    for k in range(ct.num_tiles(XQ, 1, shape=(BM, GROUP))):
        g = _a8_group(XQ, SX, W, ST, bm, bn, k, BM, BN, g)
        u = _a8_group(XQ, SX, W, ST, bm, up, k, BM, BN, u)
    gb = g.astype(ct.bfloat16).astype(ct.float32)   # match the unfused bf16 round trip
    ub = u.astype(ct.bfloat16).astype(ct.float32)
    y = _act_mul(gb, ub, GELU).astype(ct.bfloat16)
    if QOUT:
        q, s = q8(y.astype(ct.float32))
        ct.store(YQ, (bm, bn), tile=q.astype(ct.int8))
        ct.store(YS, (bm, bn), tile=s)
    else:
        ct.store(Y, (bm, bn), tile=y)


A8_TILES = None   # (BM, BN, G) override for sweeps
# Rows above which a W8A8 weight's GEMMs quantize the activations: every prefill step and no decode step, where
# reading the weights is what takes the time (with int8 activations a step took 0.3 ms longer). The experts' gate and up are
# an exception (qwen4.moe_gate_up_a8_decode). A higher limit would compute the rest of a prompt after a prefix
# cache hit in another way than the whole prompt. (The tile sizes do not matter: the int8 products are exact.)
A8_ROWS = 16


def _a8_tiles(M, fused=False):
    return A8_TILES or ((32 if M <= 32 else 64), (64 if fused else 128), 4)


@dataclass
class QWeight:
    """int8 weight [N, K] with float32 scales ST [K / GROUP, N]: W[n, k] ~= q[n, k] * ST[k // GROUP, n].
    a8: GEMMs of more than A8_ROWS rows quantize the activations too (W8A8, see quantize_act)."""
    q: DeviceTensor
    scale: DeviceTensor
    a8: bool = False

    @property
    def shape(self):
        return self.q.shape

    @property
    def nbytes(self):
        return self.q.nbytes + self.scale.nbytes

    @classmethod
    def quantize(cls, w: DeviceTensor, a8: bool = False) -> "QWeight":
        N, K = w.shape
        BR = 16
        assert N % BR == 0 and K % GROUP == 0, (N, K)
        q, st = DeviceTensor.empty((N, K), "i8"), DeviceTensor.empty((K // GROUP, N), "f32")
        launch(_quantize_groups, (N // BR, K // GROUP), w, q, st, BR)
        return cls(q, st, a8)

    def dequantize(self) -> DeviceTensor:
        """bf16 copy [N, K] (transient: large-M GEMMs dequantize once, then run the bf16 kernel)."""
        N, K = self.q.shape
        w = DeviceTensor.empty((N, K), "bf16")
        launch(_dequantize_groups, (N // 16, K // GROUP), self.q, self.scale, w, 16)
        return w

    def dequantize_host(self):
        """float32 [N, K] (tests)."""
        import numpy as np
        return self.q.numpy().astype(np.float32) * np.repeat(self.scale.numpy().T, GROUP, axis=1)


# int4 weights (weight-only, bf16 activations): symmetric, a scale per output row and group of G4 inputs,
# for the MTP draft LM head (drafts are verified, so they need not be exact). Two groups of a K tile
# share bytes: byte j of tile t holds input 2t * G4 + j in its low nibble and (2t + 1) * G4 + j in its
# high nibble, stored as q + 8 (q in [-7, 7]). The kernel then unpacks each nibble half into one whole
# group, with no interleaving. On the 248K x 2560 LM head at M <= 16 it reads ~400 GB/s (89% of peak),
# 0.84-0.87 ms vs 1.62-1.68 ms for int8; G4 = 64 was 8% slower for its extra scales.
G4 = 128
W4_TILES = {1: 64, 4: 64, 16: 32}   # M bound -> BN (occupancy 4), from a sweep of BN 32/64/128


@ct.kernel
def _quantize_w4(W, P, ST, BR: ct.Constant[int], G: ct.Constant[int]):
    r = ct.bid(0)
    t = ct.bid(1)
    lo = ct.load(W, (r, 2 * t), shape=(BR, G)).astype(ct.float32)
    hi = ct.load(W, (r, 2 * t + 1), shape=(BR, G)).astype(ct.float32)
    slo = ct.maximum(ct.max(ct.abs(lo), axis=1, keepdims=True), 1e-8) / 7.0
    shi = ct.maximum(ct.max(ct.abs(hi), axis=1, keepdims=True), 1e-8) / 7.0
    qlo = (ct.minimum(ct.maximum(ct.floor(lo / slo + 0.5), -7.0), 7.0) + 8.0).astype(ct.int32)
    qhi = (ct.minimum(ct.maximum(ct.floor(hi / shi + 0.5), -7.0), 7.0) + 8.0).astype(ct.int32)
    ct.store(P, (r, t), tile=ct.bitwise_or(qlo, ct.bitwise_lshift(qhi, 4)).astype(ct.uint8))
    ct.store(ST, (2 * t, r), tile=slo.reshape((1, BR)))
    ct.store(ST, (2 * t + 1, r), tile=shi.reshape((1, BR)))


@ct.kernel(occupancy=4)
def _matmul_nt_w4(X, P, ST, Y, BM: ct.Constant[int], BN: ct.Constant[int], G: ct.Constant[int]):
    """Y = X @ dequantize(P)^T for an int4 weight P [N, K / 2] (bytes) with scales ST [K / G, N]."""
    bn = ct.bid(0)
    bm = ct.bid(1)
    acc = ct.zeros((BM, BN), ct.float32)
    for t in range(ct.num_tiles(X, 1, shape=(BM, 2 * G))):
        b = ct.load(P, (t, bn), shape=(G, BN), order=(1, 0), padding_mode=ZERO).astype(ct.int32)
        slo = ct.load(ST, (2 * t, bn), shape=(1, BN), padding_mode=ZERO)
        shi = ct.load(ST, (2 * t + 1, bn), shape=(1, BN), padding_mode=ZERO)
        wlo = ((ct.bitwise_and(b, 15) - 8).astype(ct.float32) * slo).astype(ct.bfloat16)
        whi = ((ct.bitwise_rshift(b, 4) - 8).astype(ct.float32) * shi).astype(ct.bfloat16)
        acc = ct.mma(ct.load(X, (bm, 2 * t), shape=(BM, G), padding_mode=ZERO), wlo, acc)
        acc = ct.mma(ct.load(X, (bm, 2 * t + 1), shape=(BM, G), padding_mode=ZERO), whi, acc)
    ct.store(Y, (bm, bn), tile=acc.astype(Y.dtype))


@ct.kernel(occupancy=4)
def _matmul_nt_silu_mul_w4(X, P, ST, Y, I: int, BM: ct.Constant[int], BN: ct.Constant[int], G: ct.Constant[int],
                           GELU: ct.Constant[bool]):
    """_matmul_nt_silu_mul with an int4 weight (see _matmul_nt_w4)."""
    bn = ct.bid(0)
    bm = ct.bid(1)
    up = I // BN + bn
    g = ct.zeros((BM, BN), ct.float32)
    u = ct.zeros((BM, BN), ct.float32)
    for t in range(ct.num_tiles(X, 1, shape=(BM, 2 * G))):
        xlo = ct.load(X, (bm, 2 * t), shape=(BM, G), padding_mode=ZERO)
        xhi = ct.load(X, (bm, 2 * t + 1), shape=(BM, G), padding_mode=ZERO)
        for c in range(2):
            col = bn if c == 0 else up
            b = ct.load(P, (t, col), shape=(G, BN), order=(1, 0)).astype(ct.int32)
            slo = ct.load(ST, (2 * t, col), shape=(1, BN))
            shi = ct.load(ST, (2 * t + 1, col), shape=(1, BN))
            wlo = ((ct.bitwise_and(b, 15) - 8).astype(ct.float32) * slo).astype(ct.bfloat16)
            whi = ((ct.bitwise_rshift(b, 4) - 8).astype(ct.float32) * shi).astype(ct.bfloat16)
            if c == 0:
                g = ct.mma(xhi, whi, ct.mma(xlo, wlo, g))
            else:
                u = ct.mma(xhi, whi, ct.mma(xlo, wlo, u))
    gb = g.astype(ct.bfloat16).astype(ct.float32)   # match the unfused bf16 round trip
    ub = u.astype(ct.bfloat16).astype(ct.float32)
    ct.store(Y, (bm, bn), tile=_act_mul(gb, ub, GELU).astype(Y.dtype))


@dataclass
class Q4Weight:
    """int4 weight [N, K] packed as bytes P [N, K / 2] (layout above), float32 scales ST [K / G4, N]."""
    p: DeviceTensor
    scale: DeviceTensor

    @property
    def shape(self):
        return self.p.shape[0], self.p.shape[1] * 2

    @property
    def nbytes(self):
        return self.p.nbytes + self.scale.nbytes

    @classmethod
    def quantize(cls, w: "DeviceTensor | QWeight") -> "Q4Weight":
        """From a bf16 weight, or an int8 one (via a transient bf16 copy)."""
        if isinstance(w, QWeight):
            w = w.dequantize()
        N, K = w.shape
        BR = 16
        assert N % BR == 0 and K % (2 * G4) == 0, (N, K)
        p, st = DeviceTensor.empty((N, K // 2), "u8"), DeviceTensor.empty((K // G4, N), "f32")
        launch(_quantize_w4, (N // BR, K // (2 * G4)), w, p, st, BR, G4)
        return cls(p, st)

    def dequantize_host(self):
        """float32 [N, K] (tests)."""
        import numpy as np
        b, st = self.p.numpy().astype(np.int32), self.scale.numpy()
        N, K = self.shape
        w = np.empty((N, K), np.float32)
        for t in range(K // (2 * G4)):
            byte = b[:, t * G4:(t + 1) * G4]
            w[:, 2 * t * G4:(2 * t + 1) * G4] = ((byte & 15) - 8) * st[2 * t][:, None]
            w[:, (2 * t + 1) * G4:(2 * t + 2) * G4] = ((byte >> 4) - 8) * st[2 * t + 1][:, None]
        return w


def matmul(x: "DeviceTensor | QAct", w: "DeviceTensor | QWeight | Q4Weight", out: DeviceTensor | None = None,
           tiles=None):
    """x @ w^T; x may be a QAct for a W8A8 weight."""
    M, K = x.shape
    N = w.shape[0]
    if out is None:
        out = DeviceTensor.empty((M, N), "bf16")
    if isinstance(w, QWeight) and w.a8 and (M > A8_ROWS or isinstance(x, QAct)):
        a = quantize_act(x)
        BM, BN, G = _a8_tiles(M)
        launch(_matmul_nt_a8, (ct.cdiv(N, BN) * ct.cdiv(M, BM), 1, 1), a.q, a.sx, w.q, w.scale, out, BM, BN, G)
        return out
    assert not isinstance(x, QAct), "quantized activations need a W8A8 weight"
    if isinstance(w, Q4Weight):
        BM = 16 if M <= 16 else 32
        BN = next((bn for m, bn in W4_TILES.items() if M <= m), 32)
        launch(_matmul_nt_w4, (ct.cdiv(N, BN), ct.cdiv(M, BM)), x, w.p, w.scale, out, BM, BN, G4)
        return out
    if isinstance(w, QWeight):
        BM, BN, KG = _w8_tiles(M, N, K)
        launch(_matmul_nt_w8, (ct.cdiv(N, BN), ct.cdiv(M, BM)), x, w.q, w.scale, out, BM, BN, KG)
        return out
    BM, BN, BK = tiles or _tiles(M, N)
    launch(_matmul_nt, (ct.cdiv(N, BN), ct.cdiv(M, BM)), x, w, out, BM, BN, BK)
    return out
