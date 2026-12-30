"""The vision encoder's kernels: patches and position embeddings, LayerNorm, linear layers with a bias, 2D RoPE and attention among all patches of an image.

Tiles have power-of-two sizes, but a head has 72 dims: q, k and v are stored in rows of 80, the rest zeros, and attention takes
them as 64 + 16 (in one tile of 128 it took 3.4 times as long). The residual is f32, GEMM inputs are bf16.

Layouts (N patches, H heads of D dims)
  qkv      [N, 3 * H * D] bf16   the fused projection
  q, k, v  [H, N, 80] bf16       q and k rotated
"""

import cuda.tile as ct
import numpy as np

from qwen4_cutile.kernels.common import next_pow2
from qwen4_cutile.kernels.gemm import GELU_C, _tiles
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
WIDE = 80       # a head's row in q, k and v
NONE, GELU_TANH, GELU = 0, 1, 2     # activations of `linear`


@ct.kernel
def _patches(Pixels, HW, Out, n: int, P: ct.Constant[int]):
    """Block t: patch t, channels first. (A fourth channel makes the tile a power of two; it is not stored.)"""
    t = ct.bid(0)
    row, col = ct.load(HW, (t, 0), shape=()), ct.load(HW, (t, 1), shape=())
    x = ct.load(Pixels, (row, col, 0), shape=(P, P, 4), padding_mode=ZERO).astype(ct.float32)
    x = ct.permute(x, (2, 0, 1)).reshape((1, 4, P * P)) / 127.5 - 1.0
    ct.store(Out, (t, 0, 0), tile=ct.where(t < n, x, 0.0).astype(ct.bfloat16))


def patches(pixels: DeviceTensor, hw: DeviceTensor, n: int, P: int) -> DeviceTensor:
    """u8 [height, width, 3] -> bf16 [N, 3 * P * P] in [-1, 1]. hw: i32 [N, 2], the row and column of every patch; those from n
    on are zeros."""
    N = hw.shape[0]
    out = DeviceTensor.empty((N, 3, P * P), "bf16")
    launch(_patches, (N,), pixels, hw, out, n, P)
    return out.view(N, 3 * P * P)


@ct.function
def _between(x, y, f):
    """x * (1 - f) + y * f with each product rounded, as numpy does it. The compiler would make one fused operation of a product
    and the sum; the casts keep them apart. (A last bit here is enough to change answers about plain pictures.)"""
    x, y = ct.bitcast(x * (1.0 - f), ct.int32), ct.bitcast(y * f, ct.int32)
    return ct.bitcast(x, ct.float32) + ct.bitcast(y, ct.float32)


@ct.kernel
def _positions(Table, HW, Rows, Cols, RowF, ColF, Out, n: int, side: int, BC: ct.Constant[int]):
    """Block (t, c): BC channels of patch t, bilinear between four places of the table."""
    t, c = ct.bid(0), ct.bid(1)
    row, col = ct.load(HW, (t, 0), shape=()), ct.load(HW, (t, 1), shape=())
    r0, c0 = ct.load(Rows, (row,), shape=()), ct.load(Cols, (col,), shape=())
    r1, c1 = ct.minimum(r0 + 1, side - 1), ct.minimum(c0 + 1, side - 1)
    fr, fc = ct.load(RowF, (row,), shape=()), ct.load(ColF, (col,), shape=())
    p00 = ct.load(Table, (r0 * side + c0, c), shape=(1, BC), padding_mode=ZERO).astype(ct.float32)
    p10 = ct.load(Table, (r1 * side + c0, c), shape=(1, BC), padding_mode=ZERO).astype(ct.float32)
    p01 = ct.load(Table, (r0 * side + c1, c), shape=(1, BC), padding_mode=ZERO).astype(ct.float32)
    p11 = ct.load(Table, (r1 * side + c1, c), shape=(1, BC), padding_mode=ZERO).astype(ct.float32)
    x = _between(_between(p00, p10, fr), _between(p01, p11, fr), fc)
    ct.store(Out, (t, c), tile=ct.where(t < n, x, 0.0))


def positions(table: DeviceTensor, hw: DeviceTensor, h: int, w: int, n: int) -> DeviceTensor:
    """f32 [N, C]: the learned grid (bf16 [side * side, C]) at the h x w places from corner to corner. hw, n: as for `patches`."""
    side, (N, C) = round(table.shape[0] ** 0.5), (hw.shape[0], table.shape[1])

    def along(k):
        at = np.arange(k, dtype=np.float32) * (side - 1) / max(k - 1, 1)
        lo = np.minimum(at.astype(np.int32), side - 1)
        return DeviceTensor.from_numpy(lo, sync=False), DeviceTensor.from_numpy((at - lo).astype(np.float32), sync=False)
    (rows, row_f), (cols, col_f) = along(h), along(w)
    out = DeviceTensor.empty((N, C), "f32")
    launch(_positions, (N, ct.cdiv(C, 128)), table, hw, rows, cols, row_f, col_f, out, n, side, 128)
    return out


@ct.kernel
def _layernorm(X, W, B, Out, eps: float, inv_n: float, n: int, BR: ct.Constant[int], BH: ct.Constant[int]):
    """BR rows per block; BH >= n: the row's padding is 0."""
    i = ct.bid(0)
    x = ct.load(X, (i, 0), shape=(BR, BH), padding_mode=ZERO).astype(ct.float32)
    real = ct.arange(BH, dtype=ct.int32).reshape((1, BH)) < n
    x = ct.where(real, x - ct.sum(x, axis=1, keepdims=True) * inv_n, 0.0)
    x = x * ct.rsqrt(ct.sum(x * x, axis=1, keepdims=True) * inv_n + eps)
    w = ct.load(W, (0,), shape=(BH,), padding_mode=ZERO).astype(ct.float32).reshape((1, BH))
    b = ct.load(B, (0,), shape=(BH,), padding_mode=ZERO).astype(ct.float32).reshape((1, BH))
    ct.store(Out, (i, 0), tile=(x * w + b).astype(Out.dtype))


def layernorm(x: DeviceTensor, w: DeviceTensor, b: DeviceTensor, eps: float = 1e-6) -> DeviceTensor:
    N, n = x.shape
    out = DeviceTensor.empty((N, n), "bf16")
    launch(_layernorm, ct.cdiv(N, 4), x, w, b, out, eps, 1.0 / n, n, 4, next_pow2(n))
    return out


@ct.function
def _gelu(x):
    """x * Phi(x). erf is Abramowitz and Stegun 7.1.26 (error below 1.5e-7): cuTile has none."""
    z = ct.abs(x) * 0.7071067811865476
    t = 1.0 / (1.0 + 0.3275911 * z)
    p = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t
    tail = 0.5 * p * ct.exp(-z * z)      # Phi(-|x|)
    return x * ct.where(x < 0.0, tail, 1.0 - tail)


@ct.kernel
def _linear(X, W, B, Y, BM: ct.Constant[int], BN: ct.Constant[int], BK: ct.Constant[int], ACT: ct.Constant[int],
            ADD: ct.Constant[bool]):
    """Y = act(X @ W^T + B), or Y += that."""
    bn, bm = ct.bid(0), ct.bid(1)
    acc = ct.zeros((BM, BN), ct.float32)
    for k in range(ct.num_tiles(X, 1, shape=(BM, BK))):
        x = ct.load(X, (bm, k), shape=(BM, BK), padding_mode=ZERO)
        w = ct.load(W, (k, bn), shape=(BK, BN), order=(1, 0), padding_mode=ZERO)
        acc = ct.mma(x, w, acc)
    y = acc + ct.load(B, (bn,), shape=(BN,), padding_mode=ZERO).astype(ct.float32).reshape((1, BN))
    if ACT == GELU_TANH:
        y = 0.5 * y * (1.0 + ct.tanh(GELU_C * (y + 0.044715 * y * y * y)))
    if ACT == GELU:
        y = _gelu(y)
    if ADD:
        y = y + ct.load(Y, (bm, bn), shape=(BM, BN), padding_mode=ZERO).astype(ct.float32)
    ct.store(Y, (bm, bn), tile=y.astype(Y.dtype))


def linear(x: DeviceTensor, w: DeviceTensor, b: DeviceTensor, act: int = NONE, add_to: DeviceTensor | None = None,
           dtype: str = "bf16") -> DeviceTensor:
    """act(x @ w^T + b) as a new tensor, or added to add_to."""
    M, N = x.shape[0], w.shape[0]
    out = DeviceTensor.empty((M, N), dtype) if add_to is None else add_to
    BM, BN, BK = _tiles(M, N)
    launch(_linear, (ct.cdiv(N, BN), ct.cdiv(M, BM)), x, w, b, out, BM, BN, BK, act, add_to is not None)
    return out


@ct.kernel
def _split_rope(QKV, HW, invf, Q, K, V, H: ct.Constant[int], D: ct.Constant[int], DW: ct.Constant[int]):
    """Block (t, j): q (j = 0), k or v of all heads of patch t. Rotate-half RoPE over all D dims: of the D / 2 angles the first
    half turn by the patch's row, the others by its column. (DW: a tile that holds D; what it has beyond the arrays is not stored.)"""
    t, j = ct.bid(0), ct.bid(1)
    x = ct.load(QKV, (t, j, 0, 0), shape=(1, 1, H, DW), padding_mode=ZERO).reshape((H, DW))
    if j == 2:
        ct.store(V, (0, t, 0), tile=x.reshape((H, 1, DW)))
    else:
        half, quarter = D // 2, D // 4
        d = ct.arange(DW, dtype=ct.int32).reshape((1, DW))
        real = d < D
        partner = ct.where(d < half, d + half, ct.where(real, d - half, 0))
        rows = ct.arange(H, dtype=ct.int32).reshape((H, 1))
        xp = ct.gather(QKV, (t, j, rows, partner)).astype(ct.float32)
        f = ct.where(real, d % half, 0)
        h = ct.load(HW, (t, 0), shape=()).astype(ct.float32)
        w = ct.load(HW, (t, 1), shape=()).astype(ct.float32)
        ang = ct.where(f < quarter, h, w) * ct.gather(invf, f % quarter)
        y = x.astype(ct.float32) * ct.cos(ang) + ct.where(d < half, -xp, xp) * ct.sin(ang)
        y = ct.where(real, y, 0.0).astype(ct.bfloat16).reshape((H, 1, DW))
        if j == 0:
            ct.store(Q, (0, t, 0), tile=y)
        else:
            ct.store(K, (0, t, 0), tile=y)


def split_rope(qkv: DeviceTensor, hw: DeviceTensor, inv_freq: DeviceTensor, H: int):
    """(q, k, v) of the fused projection. hw: i32 [N, 2], the row and column of every patch; inv_freq: f32 [D / 4]."""
    N, D = qkv.shape[0], qkv.shape[1] // (3 * H)
    assert 64 < D <= WIDE and D % 4 == 0 and inv_freq.shape == (D // 4,)
    q, k, v = (DeviceTensor.empty((H, N, WIDE), "bf16") for _ in range(3))
    launch(_split_rope, (N, 3), qkv.view(N, 3, H, D), hw, inv_freq, q, k, v, H, D, next_pow2(WIDE))
    return q, k, v


@ct.function
def _head(X, h, i, B: ct.Constant[int]):
    """Rows i * B .. of head h: the first 64 dims, and the other 16."""
    return (ct.load(X, (h, i, 0), shape=(1, B, 64), padding_mode=ZERO).reshape((B, 64)),
            ct.load(X, (h, i, 4), shape=(1, B, 16), padding_mode=ZERO).reshape((B, 16)))


@ct.kernel(occupancy=2)
def _attention(Q, K, V, Out, scale: float, n: int, BQ: ct.Constant[int], BK: ct.Constant[int]):
    """Block (query tile, head): flash attention over all n keys."""
    i, h = ct.bid(0), ct.bid(1)
    q0, q1 = _head(Q, h, i, BQ)
    m = ct.full((BQ, 1), -1.0e30, ct.float32)
    l = ct.zeros((BQ, 1), ct.float32)
    o0, o1 = ct.zeros((BQ, 64), ct.float32), ct.zeros((BQ, 16), ct.float32)
    for j in range((n + BK - 1) // BK):
        k0, k1 = _head(K, h, j, BK)
        s = ct.mma(q0, ct.transpose(k0), ct.zeros((BQ, BK), ct.float32))
        s = ct.mma(q1, ct.transpose(k1), s) * scale
        s = ct.where((j * BK + ct.arange(BK, dtype=ct.int32)).reshape((1, BK)) < n, s, -1.0e30)
        m_new = ct.maximum(m, ct.max(s, axis=1, keepdims=True))
        p = ct.exp(s - m_new)
        alpha = ct.exp(m - m_new)
        l = l * alpha + ct.sum(p, axis=1, keepdims=True)
        p = p.astype(ct.bfloat16)
        v0, v1 = _head(V, h, j, BK)
        o0, o1 = ct.mma(p, v0, o0 * alpha), ct.mma(p, v1, o1 * alpha)
        m = m_new
    ct.store(Out, (i, h, 0), tile=(o0 / l).reshape((BQ, 1, 64)).astype(Out.dtype))
    ct.store(Out, (i, h, 4), tile=(o1 / l).reshape((BQ, 1, 16)).astype(Out.dtype))


def attention(q: DeviceTensor, k: DeviceTensor, v: DeviceTensor, D: int, n: int) -> DeviceTensor:
    """[N, H * D]: every patch attends to the first n, the real ones. (Tile sizes: from a sweep at N = 1024, 4096 and 16384.)"""
    H, N, _ = q.shape
    out = DeviceTensor.empty((N, H, D), "bf16")
    launch(_attention, (ct.cdiv(N, 64), H), q, k, v, out, D ** -0.5, n, 64, 64)
    return out.view(N, H * D)
