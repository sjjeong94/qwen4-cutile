"""Kernels of the DFlash2 draft model (model/dflash2.py), which fills in a block of tokens after the last one in one pass.

Rows are the tokens of all blocks, a request after the other. INFO [ROWS, 8] i32 describes them: column 0 of row t is the
token's place in its block; columns 1 to 5 of row b are for request b: its first row, tokens, position of the first one,
context slot, and the first position whose context the slot has (up to the block).
"""

import cuda.tile as ct

from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
NEG = -1.0e30
ROWS, REQUESTS, BLOCK = 16, 8, 8       # at most, all requests together; tokens per request


@ct.function
def _norm_rope(x, xp, w, wp, d, invf, pos, eps, D: ct.Constant[int]):
    """RMSNorm (weights w), then rotate-half RoPE over all D dims, of rows x [R, D]; xp, wp: the dims they turn with."""
    inv = ct.rsqrt(ct.sum(x * x, axis=1, keepdims=True) / D + eps)
    half = D // 2
    ang = pos * ct.gather(invf, d % half)
    a, b = x * inv * w, xp * inv * wp
    return a * ct.cos(ang) + ct.where(d < half, -b, b) * ct.sin(ang)


@ct.function
def _rows(QKV, t, h, W, layer, invf, pos, eps, D: ct.Constant[int]):
    """Queries or keys: rows (t, h) of QKV, each [R, 1], at positions pos [R, 1]. W [layers, D]: norm weights."""
    d = ct.arange(D, dtype=ct.int32).reshape((1, D))
    partner = (d + D // 2) % D
    x = ct.gather(QKV, (t, h, d)).astype(ct.float32)
    xp = ct.gather(QKV, (t, h, partner)).astype(ct.float32)
    w = ct.load(W, (layer, 0), shape=(1, D)).astype(ct.float32)
    wp = ct.gather(W, (layer, partner)).astype(ct.float32)
    return _norm_rope(x, xp, w, wp, d, invf, pos.astype(ct.float32), eps, D).astype(ct.bfloat16)


@ct.kernel
def _store_context(KV, slots, pos, KW, invf, Kc, Vc, eps: float, Hkv: ct.Constant[int], D: ct.Constant[int],
                   WIN: ct.Constant[int]):
    t = ct.bid(0)
    layer = ct.bid(1)
    h = layer * 2 * Hkv + ct.arange(Hkv, dtype=ct.int32).reshape((Hkv, 1))
    p = ct.load(pos, (t,), shape=())
    slot = ct.load(slots, (t,), shape=())
    k = _rows(KV, t, h, KW, layer, invf, ct.full((Hkv, 1), p, ct.int32), eps, D)
    v = ct.load(KV, (t, 2 * layer + 1, 0), shape=(1, Hkv, D))
    ct.store(Kc, (slot, layer, 0, p % WIN, 0), tile=k.reshape((1, 1, Hkv, 1, D)))
    ct.store(Vc, (slot, layer, 0, p % WIN, 0), tile=v.reshape((1, 1, Hkv, 1, D)))


def store_context(kv: DeviceTensor, slots: DeviceTensor, positions: DeviceTensor, k_norm: DeviceTensor, inv_freq: DeviceTensor,
                  k_cache: DeviceTensor, v_cache: DeviceTensor, n: int, eps: float):
    """Keys and values kv [T, layers * 2 * Hkv, D] (a layer's keys, then its values) of the first n rows go to the caches
    [slots, layers, Hkv, window, D], each position to its place modulo the window. k_norm [layers, D]."""
    _, layers, Hkv, window, D = k_cache.shape
    launch(_store_context, (n, layers), kv, slots, positions, k_norm, inv_freq, k_cache, v_cache, eps, Hkv, D, window)


@ct.function
def _attend(q, k, v, ok, scale, m, l, acc, BQ, BK):
    s = ct.where(ok, ct.mma(q, ct.transpose(k), ct.zeros((BQ, BK), ct.float32)) * scale, NEG)
    m_new = ct.maximum(m, ct.max(s, axis=1, keepdims=True))
    p = ct.exp(s - m_new)
    alpha = ct.exp(m - m_new)
    return m_new, l * alpha + ct.sum(p, axis=1, keepdims=True), ct.mma(p.astype(ct.bfloat16), v, acc * alpha)


@ct.kernel
def _attention(QKV, INFO, QW, KW, invf, Kc, Vc, Out, layer: int, eps: float, scale: float, H: ct.Constant[int],
               Hkv: ct.Constant[int], D: ct.Constant[int], WIN: ct.Constant[int], L: ct.Constant[int], HB: ct.Constant[int],
               BK: ct.Constant[int]):
    """Block (request, HB heads of a KV head): the request's tokens see its context within the window, and the tokens of their
    block up to themselves."""
    b = ct.bid(0)
    h0 = ct.bid(1) * HB
    kvh = h0 // (H // Hkv)
    row0 = ct.load(INFO, (b, 1), shape=())
    n = ct.load(INFO, (b, 2), shape=())
    pos = ct.load(INFO, (b, 3), shape=())
    slot = ct.load(INFO, (b, 4), shape=())
    lo = ct.load(INFO, (b, 5), shape=())
    if n > 0:
        BQ = L * HB
        iq = ct.arange(BQ, dtype=ct.int32).reshape((BQ, 1))
        r = iq // HB
        t = row0 + ct.minimum(r, n - 1)
        h = h0 + iq % HB
        q = _rows(QKV, t, h, QW, layer, invf, pos + r, eps, D)
        m = ct.full((BQ, 1), NEG, ct.float32)
        l = ct.zeros((BQ, 1), ct.float32)
        acc = ct.zeros((BQ, D), ct.float32)
        first = 0
        last = WIN // BK
        if pos <= WIN:
            first = lo // BK
            last = (pos + BK - 1) // BK
        for c in range(first, last):
            i = (c * BK + ct.arange(BK, dtype=ct.int32)).reshape((1, BK))
            p = pos - 1 - (pos - 1 + WIN - i) % WIN        # the latest position before the block that goes there
            ok = (p >= lo) & (p > pos + r - WIN)
            k = ct.load(Kc, (slot, layer, kvh, c, 0), shape=(1, 1, 1, BK, D)).reshape((BK, D))
            v = ct.load(Vc, (slot, layer, kvh, c, 0), shape=(1, 1, 1, BK, D)).reshape((BK, D))
            m, l, acc = _attend(q, k, v, ok, scale, m, l, acc, BQ, BK)
        j = ct.arange(L, dtype=ct.int32).reshape((L, 1))
        tk = row0 + ct.minimum(j, n - 1)
        d = ct.arange(D, dtype=ct.int32).reshape((1, D))
        k = _rows(QKV, tk, ct.full((L, 1), H + kvh, ct.int32), KW, layer, invf, pos + j, eps, D)
        v = ct.gather(QKV, (tk, H + Hkv + kvh, d))
        m, l, acc = _attend(q, k, v, j.reshape((1, L)) <= r, scale, m, l, acc, BQ, L)
        ct.scatter(Out, (t, h, d), (acc / l).astype(Out.dtype), mask=r < n)


def attention(qkv: DeviceTensor, info: DeviceTensor, q_norm: DeviceTensor, k_norm: DeviceTensor, inv_freq: DeviceTensor,
              k_cache: DeviceTensor, v_cache: DeviceTensor, out: DeviceTensor, layer: int, eps: float):
    """qkv [T, (H + 2 Hkv) * D] -> out [T, H, D]. The block's own keys and values are not kept."""
    T, H, D = out.shape
    _, _, Hkv, window, _ = k_cache.shape
    HB = 4
    launch(_attention, (REQUESTS, H // HB), qkv.view(T, H + 2 * Hkv, D), info, q_norm, k_norm, inv_freq, k_cache, v_cache, out,
           layer, eps, D ** -0.5, H, Hkv, D, window, BLOCK, HB, 64)
    return out


@ct.function
def _convolved(X, C, BASE, INFO, side: ct.Constant[int], H: ct.Constant[int], G: ct.Constant[int]):
    """Row t of X [T, H] mixed with the row before it in its block. C [T, 4 G]: what the token adds to the weights BASE
    [2 sides, 2, H], per group of channels."""
    t = ct.bid(0)
    y = ct.zeros((1, H), ct.float32)
    for j in ct.static_iter(range(2)):
        c = ct.load(C, (t, 2 * side + j), shape=(1, G)).astype(ct.float32)
        c = ct.broadcast_to(c.reshape((G, 1)), (G, H // G)).reshape((1, H))
        w = ct.load(BASE, (side, j, 0), shape=(1, 1, H)).astype(ct.float32).reshape((1, H)) + c
        x = ct.load(X, (ct.maximum(t - j, 0), 0), shape=(1, H)).astype(ct.float32)
        there = ct.load(INFO, (t, 0), shape=()) >= j
        y = y + ct.where(there, w * x, 0.0)
    return y


@ct.kernel
def _conv(X, C, BASE, INFO, Out, H: ct.Constant[int], G: ct.Constant[int]):
    y = _convolved(X, C, BASE, INFO, 0, H, G)
    ct.store(Out, (ct.bid(0), 0), tile=y.astype(Out.dtype))


@ct.kernel
def _conv_add_norm(X, C, BASE, INFO, Res, W, Out, eps: float, H: ct.Constant[int], G: ct.Constant[int]):
    t = ct.bid(0)
    y = _convolved(X, C, BASE, INFO, 1, H, G)
    res = (y + ct.load(Res, (t, 0), shape=(1, H)).astype(ct.float32)).astype(Res.dtype)
    ct.store(Res, (t, 0), tile=res)
    r = res.astype(ct.float32)
    w = ct.load(W, (0,), shape=(H,)).astype(ct.float32)
    ct.store(Out, (t, 0), tile=(r * ct.rsqrt(ct.sum(r * r) / H + eps) * w).astype(Out.dtype))


def conv(x: DeviceTensor, c: DeviceTensor, base: DeviceTensor, info: DeviceTensor, out: DeviceTensor):
    """The convolution of a sublayer's input x. c: x projected (see _convolved)."""
    T, H = x.shape
    launch(_conv, T, x, c, base, info, out, H, c.shape[1] // 4)
    return out


def conv_add_norm(x: DeviceTensor, c: DeviceTensor, base: DeviceTensor, info: DeviceTensor, residual: DeviceTensor,
                  w: DeviceTensor, out: DeviceTensor, eps: float):
    """residual += the convolution of a sublayer's output x (c: of its input); out = rmsnorm(residual) * w."""
    T, H = x.shape
    launch(_conv_add_norm, T, x, c, base, info, residual, w, out, eps, H, c.shape[1] // 4)
    return out


@ct.kernel
def _add(X, Acc, BH: ct.Constant[int]):
    t = ct.bid(0)
    c = ct.bid(1)
    ct.store(Acc, (t, c), tile=ct.load(Acc, (t, c), shape=(1, BH)) + ct.load(X, (t, c), shape=(1, BH)))


def add(x: DeviceTensor, acc: DeviceTensor):
    """acc += x, both f32 [T, H]."""
    launch(_add, (x.shape[0], x.shape[1] // 1024), x, acc, 1024)


@ct.function
def _largest(l, idx, K: ct.Constant[int], N: ct.Constant[int]):
    """The K largest of l [1, N] in order (first ones on ties), and their idx."""
    ar = ct.arange(N, dtype=ct.int32).reshape((1, N))
    kr = ct.arange(K, dtype=ct.int32).reshape((1, K))
    v = ct.full((1, K), NEG, ct.float32)
    i = ct.zeros((1, K), ct.int32)
    for k in range(K):
        a = ct.argmax(l, axis=1).astype(ct.int32).reshape((1, 1))
        v = ct.where(kr == k, ct.max(l, axis=1, keepdims=True), v)
        i = ct.where(kr == k, ct.sum(ct.where(ar == a, idx, 0), axis=1, keepdims=True), i)
        l = ct.where(ar == a, 2 * NEG, l)
    return v, i


@ct.kernel
def _top_chunks(L, CV, CI, V: int, BV: ct.Constant[int], K: ct.Constant[int]):
    t = ct.bid(0)
    c = ct.bid(1)
    idx = c * BV + ct.arange(BV, dtype=ct.int32).reshape((1, BV))
    l = ct.load(L, (t, c), shape=(1, BV), padding_mode=ZERO)
    v, i = _largest(ct.where((idx < V) & ~ct.isnan(l), l, NEG), idx, K, BV)
    ct.store(CV, (t, c), tile=v)
    ct.store(CI, (t, c), tile=i)


@ct.kernel
def _top_merge(CV, CI, OV, OI, N: ct.Constant[int], K: ct.Constant[int]):
    t = ct.bid(0)
    v, i = _largest(ct.load(CV, (t, 0), shape=(1, N)), ct.load(CI, (t, 0), shape=(1, N)), K, N)
    ct.store(OV, (t, 0), tile=v)
    ct.store(OI, (t, 0), tile=i)


def top(logits: DeviceTensor, n: int, k: int = 16) -> tuple[DeviceTensor, DeviceTensor]:
    """The k largest logits of the first n rows, in order, and their columns: f32 and i32 [T, k]."""
    T, V = logits.shape
    BV = 4096
    NC = 1 << (ct.cdiv(V, BV) - 1).bit_length()
    cv, ci = DeviceTensor.empty((T, NC * k), "f32"), DeviceTensor.empty((T, NC * k), "i32")
    launch(_top_chunks, (n, NC), logits, cv, ci, V, BV, k)
    ov, oi = DeviceTensor.empty((T, k), "f32"), DeviceTensor.empty((T, k), "i32")
    launch(_top_merge, n, cv, ci, ov, oi, NC * k, k)
    return ov, oi
