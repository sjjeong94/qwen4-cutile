"""Gated full attention (Qwen3.5): q/k RMSNorm + partial RoPE, paged KV cache, flash attention.

Layouts
  qkv      [T, (2H + 2Hkv) * D]  fused projection; viewed as [T, 2H + 2Hkv, D]
           head h query at row 2h, its output gate at 2h+1, then Hkv keys, then Hkv values
  q        [T, H, D]
  k/v cache [num_blocks, Hkv, BS, D]  (NVFP4: 9 D / 16 bytes per row; paged; slot = block * BS + offset; head-major in a block)
"""

import cuda.tile as ct

from qwen4_cutile.kernels.common import pad16
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
NEG = -1.0e30
NO_WINDOW = 1 << 30   # WIN value for attention without a sliding window
DECODE_MQ = 16   # decode GQA group padded to this many rows for the tensor cores


# The KV cache is bf16, or one of two formats that cuTile takes no arrays of; its array dtype says which, and the
# branch is resolved at compile time:
#   uint8  float8 e4m3, reinterpreted in the kernel. No scale: K after its RMSNorm and V stay within |x| < 64 on
#          this model (measured), well inside e4m3's 448.
#   int8   NVFP4, as vLLM stores it for this model: a row of D values is D / 2 bytes of e2m1 codes (sign, 3 bits;
#          byte b holds values b and D / 2 + b), then an e4m3 scale (largest magnitude / 6) per 16 values.
@ct.function
def _nvfp4_unpack(codes, scales):
    """[R, D / 2] codes and [R, D / 16] scales, as stored, to [R, D] bf16 (exact: 6 significant bits)."""
    R, HD = codes.shape
    c = ct.bitcast(codes, ct.uint8).astype(ct.uint32)
    c = ct.cat((c & 15, c >> 4), axis=1)
    twice = ((ct.uint32(0xC8643210) >> ((c & 7) * 4)) & 15).astype(ct.float32)   # 2 * (0 .5 1 1.5 2 3 4 6)
    s = ct.bitcast(scales, ct.float8_e4m3fn).astype(ct.float32) * 0.5
    x = (ct.where((c & 8) > 0, -twice, twice).reshape((R, HD // 8, 16)) * s.reshape((R, HD // 8, 1)))
    return x.reshape((R, 2 * HD)).astype(ct.bfloat16)


@ct.function
def _nvfp4_pack(x):
    """[R, D] to (codes, scales); rounds to nearest even, without a division (as vLLM's _store_qat_row)."""
    R, D = x.shape
    g = x.astype(ct.float32).reshape((R, D // 16, 16))
    a = ct.abs(g)
    s8 = ct.minimum(ct.maximum(ct.max(a, axis=2, keepdims=True) * (1.0 / 6.0), 0.001953125), 448.0).astype(
        ct.float8_e4m3fn)
    s = s8.astype(ct.float32)
    c = (ct.where(a > 0.25 * s, 1, 0) + ct.where(a >= 0.75 * s, 1, 0) + ct.where(a > 1.25 * s, 1, 0)
         + ct.where(a >= 1.75 * s, 1, 0) + ct.where(a > 2.5 * s, 1, 0) + ct.where(a >= 3.5 * s, 1, 0)
         + ct.where(a > 5.0 * s, 1, 0) + ct.where(g < 0.0, 8, 0)).astype(ct.uint32).reshape((R, D))
    lo = ct.extract(c, (0, 0), shape=(R, D // 2))
    hi = ct.extract(c, (0, 1), shape=(R, D // 2))
    return (ct.bitcast((lo | (hi << 4)).astype(ct.uint8), ct.int8),
            ct.bitcast(s8.reshape((R, D // 16)), ct.int8))


@ct.function
def _kv_stored(Cache, index, shape):
    """A tile of a KV cache: fp8 as bf16, NVFP4 as it is stored."""
    x = ct.load(Cache, index, shape=shape)
    if Cache.dtype == ct.uint8:
        return ct.bitcast(x, ct.float8_e4m3fn).astype(ct.bfloat16)
    return x


@ct.function
def _kv_load(Cache, index, shape):
    if Cache.dtype == ct.int8:
        b, h, j = index
        R, D = shape[2], shape[3]
        return _nvfp4_unpack(_kv_stored(Cache, (b, h, j, 0), (1, 1, R, D // 2)).reshape((R, D // 2)),
                             _kv_stored(Cache, (b, h, j, 8), (1, 1, R, D // 16)).reshape((R, D // 16))).reshape(shape)
    return _kv_stored(Cache, (*index, 0), shape)


@ct.function
def _kv_store(Cache, blk, off, tile):
    """tile [1, heads, 1, D]: one position of a block."""
    if Cache.dtype == ct.int8:
        _, R, _, D = tile.shape
        codes, scales = _nvfp4_pack(tile.reshape((R, D)))
        ct.store(Cache, (blk, 0, off, 0), tile=codes.reshape((1, R, 1, D // 2)))
        ct.store(Cache, (blk, 0, off, 8), tile=scales.reshape((1, R, 1, D // 16)))
    elif Cache.dtype == ct.uint8:
        ct.store(Cache, (blk, 0, off, 0), tile=ct.bitcast(tile.astype(ct.float8_e4m3fn), ct.uint8))
    else:
        ct.store(Cache, (blk, 0, off, 0), tile=tile)


# Blocks from NG on lie in a second pair of arrays (KH, VH: the host tier, see Qwen4Cache). HOSTED is a constant:
# without a host tier the kernels are compiled without the branch.
@ct.function
def _kv_tile(Cache, Host, NG, blk, kvh, j, shape, HOSTED: ct.Constant[bool]):
    if HOSTED:
        if blk < NG:
            x = _kv_load(Cache, (blk, kvh, j), shape)
        else:
            x = _kv_load(Host, (blk - NG, kvh, j), shape)
        return x
    return _kv_load(Cache, (blk, kvh, j), shape)


@ct.function
def _kv_gather(Cache, Host, NG, blk, kvh, off, D: ct.Constant[int], HOSTED: ct.Constant[bool]):
    if HOSTED:
        near = blk < NG
        # (two gathers with masks do not compile, cuda-tile 1.8.1; the masked one saves the PCIe reads)
        x = _kv_rows(Cache, ct.where(near, blk, 0), kvh, off, D, near, False)
        y = _kv_rows(Host, blk - NG, kvh, off, D, blk >= NG, True)
        return ct.where(near, x, y)
    return _kv_rows(Cache, blk, kvh, off, D, blk >= 0, False)


@ct.function
def _kv_rows(Cache, blk, kvh, off, D: ct.Constant[int], mask, MASKED: ct.Constant[bool]):
    """Rows (blk, off) [R, 1] of a KV head as [R, D] bf16."""
    if Cache.dtype == ct.int8:
        c = ct.arange(D // 2, dtype=ct.int32).reshape((1, D // 2))
        s = (D // 2 + ct.arange(D // 16, dtype=ct.int32)).reshape((1, D // 16))
        if MASKED:
            return _nvfp4_unpack(ct.gather(Cache, (blk, kvh, off, c), mask=mask), ct.gather(Cache, (blk, kvh, off, s), mask=mask))
        return _nvfp4_unpack(ct.gather(Cache, (blk, kvh, off, c)), ct.gather(Cache, (blk, kvh, off, s)))
    d = ct.arange(D, dtype=ct.int32).reshape((1, D))
    if MASKED:
        x = ct.gather(Cache, (blk, kvh, off, d), mask=mask)
    else:
        x = ct.gather(Cache, (blk, kvh, off, d))
    if Cache.dtype == ct.uint8:
        return ct.bitcast(x, ct.float8_e4m3fn).astype(ct.bfloat16)
    return x


@ct.function
def _norm_rope(QKV, t, rows, NW, invf, p3, eps, D: ct.Constant[int], RD: ct.Constant[int],
               SH: ct.Constant[int], SW: ct.Constant[int]):
    """RMSNorm (1 + w) then rotate-half M-RoPE on the first RD dims of qkv[t, rows]: [R, D] bf16."""
    d = ct.arange(D, dtype=ct.int32).reshape((1, D))
    half = RD // 2
    partner = ct.where(d < half, d + half, ct.where(d < RD, d - half, d))
    x = ct.gather(QKV, (t, rows, d)).astype(ct.float32)
    xp = ct.gather(QKV, (t, rows, partner)).astype(ct.float32)
    w = ct.load(NW, (0,), shape=(D,)).astype(ct.float32).reshape((1, D))
    wp = ct.gather(NW, partner).astype(ct.float32)
    inv = ct.rsqrt(ct.sum(x * x, axis=1, keepdims=True) / D + eps)
    xn = (x * inv * (1.0 + w)).astype(ct.bfloat16).astype(ct.float32)
    xpn = (xp * inv * (1.0 + wp)).astype(ct.bfloat16).astype(ct.float32)
    # interleaved M-RoPE: frequency i uses position component h (i % 3 == 1, i < SH), w (i % 3 == 2,
    # i < SW) or t; text tokens have t == h == w
    fi = d % half
    pt, ph, pw = p3
    p = ct.where(((fi % 3) == 1) & (fi < SH), ph, ct.where(((fi % 3) == 2) & (fi < SW), pw, pt))
    ang = p * ct.gather(invf, fi)
    rot = ct.where(d < half, -xpn, xpn)
    return ct.where(d < RD, xn * ct.cos(ang) + rot * ct.sin(ang), xn).astype(ct.bfloat16)


@ct.kernel
def _qk_norm_rope_store(QKV, pos, slots, QW, KW, invf, Qout, Kc, Vc, KH, VH, NG: int, eps: float,
                        H: ct.Constant[int], Hkv: ct.Constant[int], D: ct.Constant[int],
                        RD: ct.Constant[int], BS: ct.Constant[int], SH: ct.Constant[int], SW: ct.Constant[int],
                        HOSTED: ct.Constant[bool]):
    """One block per (token, q heads | k and v heads). q head j is row 2j of qkv (its gate is row
    2j + 1), k heads are rows 2H.., v heads rows 2H + Hkv.."""
    t = ct.bid(0)
    j = ct.bid(1)
    p3 = (ct.load(pos, (t, 0), shape=()).astype(ct.float32), ct.load(pos, (t, 1), shape=()).astype(ct.float32),
          ct.load(pos, (t, 2), shape=()).astype(ct.float32))
    if j == 0:
        rows = 2 * ct.arange(H, dtype=ct.int32).reshape((H, 1))
        q = _norm_rope(QKV, t, rows, QW, invf, p3, eps, D, RD, SH, SW)
        ct.store(Qout, (t, 0, 0), tile=q.reshape((1, H, D)))
    else:
        rows = 2 * H + ct.arange(Hkv, dtype=ct.int32).reshape((Hkv, 1))
        k = _norm_rope(QKV, t, rows, KW, invf, p3, eps, D, RD, SH, SW)
        slot = ct.load(slots, (t,), shape=())
        blk = slot // BS
        off = slot % BS
        v = ct.load(QKV, (t, (2 * H + Hkv) // Hkv, 0), shape=(1, Hkv, D))
        near = True
        if HOSTED:
            near = blk < NG
            if blk >= NG:
                _kv_store(KH, blk - NG, off, k.reshape((1, Hkv, 1, D)))
                _kv_store(VH, blk - NG, off, v.reshape((1, Hkv, 1, D)))
        if near:
            _kv_store(Kc, blk, off, k.reshape((1, Hkv, 1, D)))
            _kv_store(Vc, blk, off, v.reshape((1, Hkv, 1, D)))


def _host(host, k_cache, v_cache):
    """Kernel arguments (KH, VH, NG) for host = (keys, values) of the blocks beyond the caches' own, or None."""
    return (*(host or (k_cache, v_cache)), k_cache.shape[0])


def qk_norm_rope_store(qkv, positions, slot_mapping, q_norm_w, k_norm_w, inv_freq,
                       q_out, k_cache, v_cache, eps, H, Hkv, D, rotary_dim, n_tokens=None, mrope_section=(11, 11, 10), host=None):
    """positions: int32 [T, 3] (t, h, w) rotary positions; slot_mapping: KV cache slot per token."""
    T = qkv.shape[0]
    qkv3 = qkv.view(T, 2 * H + 2 * Hkv, D)
    BS = k_cache.shape[2]
    assert (2 * H + Hkv) % Hkv == 0
    launch(_qk_norm_rope_store, (n_tokens or T, 2), qkv3, positions, slot_mapping, q_norm_w, k_norm_w,
           inv_freq, q_out, k_cache, v_cache, *_host(host, k_cache, v_cache), eps, H, Hkv, D, rotary_dim, BS,
           3 * mrope_section[1], 3 * mrope_section[2], host is not None)


@ct.kernel(occupancy=2)
def _attn_prefill(Q, Kc, Vc, KH, VH, G, Out, BT, TI, scale: float, NG: int, t0: int,
                  BQ: ct.Constant[int], BS: ct.Constant[int], D: ct.Constant[int],
                  GQA: ct.Constant[int], BK: ct.Constant[int], GATED: ct.Constant[bool], WIN: ct.Constant[int],
                  HOSTED: ct.Constant[bool]):
    """One block per (query tile from t0 on, head). Keys and values are read in BK-row slices of the BS-row cache
    blocks. Small tiles (BQ = BK = 32, D = 256) keep two blocks per SM; tiles run last-first, so the
    longest (latest queries) start first and the short ones fill the tail.
    GATED: multiply by sigmoid(G) (Qwen3.5); WIN: a query at p sees keys in (p - WIN, p]."""
    ti = t0 + ct.num_blocks(0) - 1 - ct.bid(0)
    h = ct.bid(1)
    seq = ct.load(TI, (ti, 0), shape=())
    q0 = ct.load(TI, (ti, 1), shape=())
    qlen = ct.load(TI, (ti, 2), shape=())
    pos0 = ct.load(TI, (ti, 3), shape=())
    kvh = h // GQA

    Qs = Q.slice(0, q0, q0 + qlen)
    q = ct.load(Qs, (0, h, 0), shape=(BQ, 1, D), padding_mode=ZERO).reshape((BQ, D))
    qpos = (pos0 + ct.arange(BQ, dtype=ct.int32)).reshape((BQ, 1))

    m = ct.full((BQ, 1), NEG, ct.float32)
    l = ct.zeros((BQ, 1), ct.float32)
    acc = ct.zeros((BQ, D), ct.float32)
    R = BS // BK
    for j in range(ct.maximum(pos0 - WIN + 1, 0) // BK, (pos0 + qlen + BK - 1) // BK):
        kpos = (j * BK + ct.arange(BK, dtype=ct.int32)).reshape((1, BK))
        ok = (kpos <= qpos) & (kpos > qpos - WIN)
        blk = ct.load(BT, (seq, j // R), shape=())
        k = _kv_tile(Kc, KH, NG, blk, kvh, j % R, (1, 1, BK, D), HOSTED).reshape((BK, D))
        s = ct.mma(q, ct.transpose(k), ct.zeros((BQ, BK), ct.float32)) * scale
        s = ct.where(ok, s, NEG)
        m_new = ct.maximum(m, ct.max(s, axis=1, keepdims=True))
        p = ct.exp(s - m_new)
        alpha = ct.exp(m - m_new)
        l = l * alpha + ct.sum(p, axis=1, keepdims=True)
        v = _kv_tile(Vc, VH, NG, blk, kvh, j % R, (1, 1, BK, D), HOSTED).reshape((BK, D))
        acc = ct.mma(p.astype(ct.bfloat16), v, acc * alpha)
        m = m_new

    o = acc / l
    if GATED:
        Gs = G.slice(0, q0, q0 + qlen)
        g = ct.load(Gs, (0, h, 0), shape=(BQ, 1, D), padding_mode=ZERO).reshape((BQ, D)).astype(ct.float32)
        o = o.astype(ct.bfloat16).astype(ct.float32) * (1.0 / (1.0 + ct.exp(-g)))
    Os = Out.slice(0, q0, q0 + qlen)
    ct.store(Os, (0, h, 0), tile=o.reshape((BQ, 1, D)).astype(Out.dtype))


# Prefill attention where each query sees a selection of the keys (Qwen4's indexer, kernels/indexer.py). A tile of 32
# queries together selects most of a long prompt, so only SQ neighbouring queries share the keys that any of them
# selected, which are listed first.
SQ = 4        # queries per block: 8 read fewer keys, but took 165 ms instead of 93 (see below), 2 took 135
NGC = 8       # groups of keys per tile (4 or 16: slower)


@ct.kernel
def _shared_keys(MASK, BT, TI, AT, SEES, CNT, t0: int, m0: int, BQ: ct.Constant[int], SQ: ct.Constant[int],
                 BS: ct.Constant[int], KG: ct.Constant[int], BC: ct.Constant[int]):
    """Block b: SQ queries of prefill tile t0 + b // (BQ // SQ) (MASK's first row: query m0). AT[b, :CNT[b]]: where the
    groups of KG keys that one or more of them see lie in the KV cache (cache block * (BS // KG) + group within it), in the
    order of their positions. Bit i * KG + r of SEES[b, j]: query i sees key r of the group."""
    b = ct.bid(0)
    ti = t0 + b // (BQ // SQ)
    sub = b % (BQ // SQ)
    seq = ct.load(TI, (ti, 0), shape=())
    q0 = ct.load(TI, (ti, 1), shape=())
    qlen = ct.load(TI, (ti, 2), shape=())
    pos = ct.load(TI, (ti, 3), shape=()) + sub * SQ
    n = 0
    if sub * SQ < qlen:
        M = MASK.slice(0, q0 - m0, q0 - m0 + qlen)       # (rows past the tile's last query: no flags)
        i = ct.arange(SQ, dtype=ct.int32).reshape((SQ, 1))
        R = BS // KG
        for c in range((pos + SQ - 1) // KG // BC + 1):
            g = c * BC + ct.arange(BC, dtype=ct.int32).reshape((1, BC))
            seen = ct.minimum(ct.maximum(pos + i + 1 - g * KG, 0), KG)       # keys up to the query's own position
            flags = ct.load(M, (sub, c), shape=(SQ, BC), padding_mode=ZERO).astype(ct.int32)
            keys = ct.bitwise_lshift(ct.bitwise_lshift(ct.ones((SQ, BC), ct.int32), seen) - 1, i * KG)
            sees = ct.sum(ct.where(flags > 0, keys, 0), axis=0, keepdims=True)
            take = sees > 0
            blk = ct.load(BT, (seq, c), shape=(1, BC // R), padding_mode=ZERO).reshape((BC // R, 1))
            at = (ct.where(ct.ones((BC // R, R), ct.int32) > 0, blk, 0) * R).reshape((1, BC)) + g % R
            j = n + ct.cumsum(ct.where(take, 1, 0), axis=1) - 1
            ct.scatter(AT, (b, j), at, mask=take)
            ct.scatter(SEES, (b, j), sees, mask=take)
            n = n + ct.sum(ct.where(take, 1, 0))
    ct.store(CNT, (b,), tile=n)


@ct.function
def _group(Cache, Host, NG, at, x, kvh, R, c, KG, W: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """[KG, W]: the group of keys (or values) at[x], columns c * W to (c + 1) * W of its rows (see _kv_stored)."""
    a = ct.extract(at, (x,), shape=(1,)).reshape(())
    if HOSTED:
        if a // R < NG:
            y = _kv_stored(Cache, (a // R, kvh, a % R, c), (1, 1, KG, W))
        else:
            y = _kv_stored(Host, (a // R - NG, kvh, a % R, c), (1, 1, KG, W))
        return y.reshape((KG, W))
    return _kv_stored(Cache, (a // R, kvh, a % R, c), (1, 1, KG, W)).reshape((KG, W))


@ct.function
def _eight(Cache, Host, NG, at, kvh, R, c, KG, W: ct.Constant[int], HOSTED: ct.Constant[bool]):
    g = lambda x: _group(Cache, Host, NG, at, x, kvh, R, c, KG, W, HOSTED)
    two = lambda x: ct.cat((g(x), g(x + 1)), axis=0)
    four = lambda x: ct.cat((two(x), two(x + 2)), axis=0)
    return ct.cat((four(0), four(4)), axis=0)


@ct.function
def _groups(Cache, Host, NG, at, kvh, R, KG, D: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """[8 * KG, D] bf16: the keys (or values) of the 8 groups at[8]. A tile load per group: gathering the rows one by one
    took three times as long. (NVFP4 is unpacked for all of them at once: 163 ms instead of 278, see below.)"""
    if Cache.dtype == ct.int8:
        return _nvfp4_unpack(_eight(Cache, Host, NG, at, kvh, R, 0, KG, D // 2, HOSTED),
                             _eight(Cache, Host, NG, at, kvh, R, 8, KG, D // 16, HOSTED))
    return _eight(Cache, Host, NG, at, kvh, R, 0, KG, D, HOSTED)


@ct.kernel(occupancy=8)      # 4: 166 ms instead of 93 for 4,096 queries (10 layers) at 28K tokens, 2: 203
def _attn_prefill_sparse(Q, Kc, Vc, KH, VH, G, Out, TI, AT, SEES, CNT, scale: float, NG: int, t0: int,
                         BQ: ct.Constant[int], SQ: ct.Constant[int], BS: ct.Constant[int], D: ct.Constant[int],
                         GQA: ct.Constant[int], KG: ct.Constant[int], NGC: ct.Constant[int], GATED: ct.Constant[bool],
                         HOSTED: ct.Constant[bool]):
    """Block (b, KV head): the SQ queries of _shared_keys' block b with all heads of that KV head, over the keys listed
    for them."""
    b = ct.bid(0)
    kvh = ct.bid(1)
    cnt = ct.load(CNT, (b,), shape=())
    if cnt > 0:
        ti = t0 + b // (BQ // SQ)
        sub = b % (BQ // SQ)
        q0 = ct.load(TI, (ti, 1), shape=())
        qlen = ct.load(TI, (ti, 2), shape=())
        R0, CK, R = SQ * GQA, NGC * KG, BS // KG
        q = ct.load(Q.slice(0, q0, q0 + qlen), (sub, kvh, 0), shape=(SQ, GQA, D), padding_mode=ZERO).reshape((R0, D))
        bit = (ct.arange(SQ, dtype=ct.int32).reshape((SQ, 1, 1)) * KG + ct.arange(KG, dtype=ct.int32).reshape((1, 1, KG)))
        m = ct.full((R0, 1), NEG, ct.float32)
        l = ct.zeros((R0, 1), ct.float32)
        acc = ct.zeros((R0, D), ct.float32)
        # The last tile is filled up with the last group (the queries' own, so it is on the GPU), which no query sees there.
        # Any other place may not be the sequence's: free cache blocks hold experts, whose bytes can be infinite numbers,
        # and 0 * inf is NaN.
        last = ct.load(AT, (b, cnt - 1), shape=())
        for j in range((cnt + NGC - 1) // NGC):
            real = j * NGC + ct.arange(NGC, dtype=ct.int32) < cnt
            at = ct.where(real, ct.load(AT, (b, j), shape=(1, NGC)).reshape((NGC,)), last)
            sees = ct.where(real, ct.load(SEES, (b, j), shape=(1, NGC)).reshape((NGC,)), 0)
            ok = ct.bitwise_and(ct.bitwise_rshift(sees.reshape((1, NGC, 1)), bit), 1).reshape((SQ, 1, CK))
            ok = ct.where(ok > 0, ct.ones((SQ, GQA, CK), ct.int32), 0).reshape((R0, CK)) > 0
            k = _groups(Kc, KH, NG, at, kvh, R, KG, D, HOSTED)
            s = ct.mma(q, ct.transpose(k), ct.zeros((R0, CK), ct.float32)) * scale
            s = ct.where(ok, s, NEG)
            m_new = ct.maximum(m, ct.max(s, axis=1, keepdims=True))
            p = ct.exp(s - m_new)
            alpha = ct.exp(m - m_new)
            l = l * alpha + ct.sum(p, axis=1, keepdims=True)
            v = _groups(Vc, VH, NG, at, kvh, R, KG, D, HOSTED)
            acc = ct.mma(p.astype(ct.bfloat16), v, acc * alpha)
            m = m_new
        o = acc / l
        if GATED:
            g = ct.load(G.slice(0, q0, q0 + qlen), (sub, kvh, 0), shape=(SQ, GQA, D), padding_mode=ZERO)
            o = o.astype(ct.bfloat16).astype(ct.float32) * (1.0 / (1.0 + ct.exp(-g.reshape((R0, D)).astype(ct.float32))))
        ct.store(Out.slice(0, q0, q0 + qlen), (sub, kvh, 0), tile=o.reshape((SQ, GQA, D)).astype(Out.dtype))


@ct.kernel
def _attn_decode(Q, Kc, Vc, KH, VH, G, Out, BT, DI, MASK, scale: float, NG: int,
                 BS: ct.Constant[int], D: ct.Constant[int], GQA: ct.Constant[int], MQ: ct.Constant[int],
                 GATED: ct.Constant[bool], WIN: ct.Constant[int], SPARSE: ct.Constant[bool], KG: ct.Constant[int],
                 HOSTED: ct.Constant[bool]):
    """One query token per sequence; a block handles the GQA group of one KV head."""
    i = ct.bid(0)
    kvh = ct.bid(1)
    t = ct.load(DI, (i, 0), shape=())        # token row in Q
    seqlen = ct.load(DI, (i, 1), shape=())   # kv length incl. this token
    seq = ct.load(DI, (i, 2), shape=())      # row in block table
    m, l, acc = _decode_partial(Q, Kc, Vc, KH, VH, NG, BT, MASK, t, seqlen, seq, kvh, ct.maximum(seqlen - WIN, 0) // BS,
                                (seqlen + BS - 1) // BS, scale, BS, D, GQA, MQ, WIN, SPARSE, KG, HOSTED)
    o = acc / l
    if GATED:
        g = ct.load(G, (t, kvh, 0), shape=(1, GQA, D)).reshape((GQA, D)).astype(ct.float32)
        o = o.astype(ct.bfloat16).astype(ct.float32) * (1.0 / (1.0 + ct.exp(-g)))
    ct.store(Out, (t, kvh, 0), tile=o.reshape((1, GQA, D)).astype(Out.dtype))


@ct.function
def _decode_partial(Q, Kc, Vc, KH, VH, NG, BT, MASK, t, seqlen, seq, kvh, b0, b1, scale,
                    BS: ct.Constant[int], D: ct.Constant[int], GQA: ct.Constant[int], MQ: ct.Constant[int],
                    WIN: ct.Constant[int], SPARSE: ct.Constant[bool], KG: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """Online-softmax attention of one GQA group over KV blocks [b0, b1). Returns (m, l, acc).

    The GQA group (4 query heads) is zero-padded to MQ rows: an mma with 4 rows runs far below
    tensor-core rate (measured 1.7x slower end to end), 16 rows reaches DRAM bandwidth."""
    q = ct.load(Q, (t, kvh, 0), shape=(1, GQA, D)).reshape((GQA, D))
    if MQ >= 2 * GQA:
        q = ct.cat((q, ct.zeros((GQA, D), q.dtype)), axis=0)
    if MQ >= 4 * GQA:
        q = ct.cat((q, ct.zeros((2 * GQA, D), q.dtype)), axis=0)
    m = ct.full((MQ, 1), NEG, ct.float32)
    l = ct.zeros((MQ, 1), ct.float32)
    acc = ct.zeros((MQ, D), ct.float32)
    for b in range(b0, b1):
        kpos = (b * BS + ct.arange(BS, dtype=ct.int32)).reshape((1, BS))
        ok = (kpos < seqlen) & (kpos >= seqlen - WIN)
        go = True
        if SPARSE:   # Qwen4 indexer: only the selected key groups; skip blocks with none
            ok = ok & (ct.gather(MASK, (t, kpos // KG)) > 0)
            go = ct.sum(ct.where(ok, 1, 0)) > 0
        if go:
            blk = ct.load(BT, (seq, b), shape=())
            k = _kv_tile(Kc, KH, NG, blk, kvh, 0, (1, 1, BS, D), HOSTED).reshape((BS, D))
            s = ct.mma(q, ct.transpose(k), ct.zeros((MQ, BS), ct.float32)) * scale
            s = ct.where(ok, s, NEG)
            m_new = ct.maximum(m, ct.max(s, axis=1, keepdims=True))
            p = ct.exp(s - m_new)
            alpha = ct.exp(m - m_new)
            l = l * alpha + ct.sum(p, axis=1, keepdims=True)
            v = _kv_tile(Vc, VH, NG, blk, kvh, 0, (1, 1, BS, D), HOSTED).reshape((BS, D))
            acc = ct.mma(p.astype(ct.bfloat16), v, acc * alpha)
            m = m_new
    if MQ > GQA:
        m = ct.extract(m, (0, 0), shape=(GQA, 1))
        l = ct.extract(l, (0, 0), shape=(GQA, 1))
        acc = ct.extract(acc, (0, 0), shape=(GQA, D))
    return m, l, acc


@ct.kernel
def _attn_decode_split(Q, Kc, Vc, KH, VH, BT, DI, MASK, Mo, Lo, Oo, scale: float, split_blocks: int, NG: int,
                       BS: ct.Constant[int], D: ct.Constant[int], GQA: ct.Constant[int],
                       MQ: ct.Constant[int], WIN: ct.Constant[int], SPARSE: ct.Constant[bool],
                       KG: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """Flash-decoding pass 1: partial attention over KV blocks [w + s*split_blocks, w + (s+1)*split_blocks),
    w the first block in the window."""
    i = ct.bid(0)
    kvh = ct.bid(1)
    sp = ct.bid(2)
    t = ct.load(DI, (i, 0), shape=())
    seqlen = ct.load(DI, (i, 1), shape=())
    seq = ct.load(DI, (i, 2), shape=())
    b0 = ct.maximum(seqlen - WIN, 0) // BS + sp * split_blocks
    b1 = ct.minimum(b0 + split_blocks, (seqlen + BS - 1) // BS)
    m, l, acc = _decode_partial(Q, Kc, Vc, KH, VH, NG, BT, MASK, t, seqlen, seq, kvh, b0, b1, scale, BS, D, GQA, MQ, WIN,
                                SPARSE, KG, HOSTED)
    ct.store(Mo, (i, kvh, sp, 0), tile=m.reshape((1, 1, 1, GQA)))
    ct.store(Lo, (i, kvh, sp, 0), tile=l.reshape((1, 1, 1, GQA)))
    ct.store(Oo, (i, kvh, sp, 0, 0), tile=acc.reshape((1, 1, 1, GQA, D)))


@ct.kernel
def _attn_decode_combine(Mo, Lo, Oo, G, DI, Out, n_splits: int, split_blocks: int,
                         BS: ct.Constant[int], D: ct.Constant[int], GQA: ct.Constant[int],
                         GATED: ct.Constant[bool], WIN: ct.Constant[int], ALL: ct.Constant[bool]):
    """Flash-decoding pass 2: merge the partial (max, sum, acc) of each split, apply the gate."""
    i = ct.bid(0)
    kvh = ct.bid(1)
    t = ct.load(DI, (i, 0), shape=())
    seqlen = ct.load(DI, (i, 1), shape=())
    nb = (seqlen + BS - 1) // BS - ct.maximum(seqlen - WIN, 0) // BS
    used = ct.minimum(n_splits, (nb + split_blocks - 1) // split_blocks)
    if ALL:   # _attn_decode_sparse writes every split
        used = n_splits
    m = ct.full((GQA, 1), NEG, ct.float32)
    l = ct.zeros((GQA, 1), ct.float32)
    acc = ct.zeros((GQA, D), ct.float32)
    for s in range(used):
        ms = ct.load(Mo, (i, kvh, s, 0), shape=(1, 1, 1, GQA)).reshape((GQA, 1))
        ls = ct.load(Lo, (i, kvh, s, 0), shape=(1, 1, 1, GQA)).reshape((GQA, 1))
        os_ = ct.load(Oo, (i, kvh, s, 0, 0), shape=(1, 1, 1, GQA, D)).reshape((GQA, D))
        m_new = ct.maximum(m, ms)
        a = ct.exp(m - m_new)
        b = ct.exp(ms - m_new)
        l = l * a + ls * b
        acc = acc * a + os_ * b
        m = m_new
    o = acc / l
    if GATED:
        g = ct.load(G, (t, kvh, 0), shape=(1, GQA, D)).reshape((GQA, D)).astype(ct.float32)
        o = o.astype(ct.bfloat16).astype(ct.float32) * (1.0 / (1.0 + ct.exp(-g)))
    ct.store(Out, (t, kvh, 0), tile=o.reshape((1, GQA, D)).astype(Out.dtype))


@ct.function
def _sparse_keys(q, Kc, Vc, KH, VH, NG, BT, seq, kvh, kp, ok, m, l, acc, scale, BS: ct.Constant[int], D: ct.Constant[int],
                 MQ: ct.Constant[int], CK: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """Online-softmax step over CK keys at arbitrary positions kp [CK] (ok: which are real)."""
    kpc = ct.where(ok, kp, 0).reshape((CK, 1))
    blk = ct.gather(BT, (seq, kpc // BS))
    off = kpc % BS
    k = _kv_gather(Kc, KH, NG, blk, kvh, off, D, HOSTED)
    v = _kv_gather(Vc, VH, NG, blk, kvh, off, D, HOSTED)
    s = ct.mma(q, ct.transpose(k), ct.zeros((MQ, CK), ct.float32)) * scale
    s = ct.where(ok.reshape((1, CK)), s, NEG)
    m_new = ct.maximum(m, ct.max(s, axis=1, keepdims=True))
    p = ct.exp(s - m_new)
    alpha = ct.exp(m - m_new)
    l = l * alpha + ct.sum(p, axis=1, keepdims=True)
    acc = ct.mma(p.astype(ct.bfloat16), v, acc * alpha)
    return m_new, l, acc


@ct.kernel
def _attn_decode_sparse(Q, Kc, Vc, KH, VH, BT, DI, LIST, CNT, Mo, Lo, Oo, scale: float, per: int, NG: int,
                        BS: ct.Constant[int], D: ct.Constant[int], GQA: ct.Constant[int], MQ: ct.Constant[int],
                        KG: ct.Constant[int], CK: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """Flash-decoding pass 1 over the keys Qwen4's indexer selected: the groups LIST[t, :CNT[t]] (KG
    positions each) and the token's own incomplete group. Chunk j < nlist holds CK / KG listed groups,
    chunk nlist the incomplete group; split s takes chunks [s * per, (s + 1) * per). Gathers only
    the selected keys (at 30K tokens of context 2K of them, instead of every block they touch)."""
    i = ct.bid(0)
    kvh = ct.bid(1)
    sp = ct.bid(2)
    t = ct.load(DI, (i, 0), shape=())
    seqlen = ct.load(DI, (i, 1), shape=())
    seq = ct.load(DI, (i, 2), shape=())
    cnt = ct.load(CNT, (t,), shape=())
    complete = seqlen // KG
    NGC = CK // KG
    nlist = (cnt + NGC - 1) // NGC
    q = ct.load(Q, (t, kvh, 0), shape=(1, GQA, D)).reshape((GQA, D))
    if MQ >= 2 * GQA:
        q = ct.cat((q, ct.zeros((GQA, D), q.dtype)), axis=0)
    if MQ >= 4 * GQA:
        q = ct.cat((q, ct.zeros((2 * GQA, D), q.dtype)), axis=0)
    m = ct.full((MQ, 1), NEG, ct.float32)
    l = ct.zeros((MQ, 1), ct.float32)
    acc = ct.zeros((MQ, D), ct.float32)
    r = ct.arange(KG, dtype=ct.int32).reshape((1, KG))
    for j in range(sp * per, ct.minimum((sp + 1) * per, nlist + 1)):
        if j < nlist:
            gi = (j * NGC + ct.arange(NGC, dtype=ct.int32)).reshape((NGC, 1))
            g = ct.gather(LIST, (t, gi), mask=gi < cnt)
            kp = (g * KG + r).reshape((CK,))
            ok = ((gi < cnt) & (r >= 0)).reshape((CK,))
        else:
            kp = complete * KG + ct.arange(CK, dtype=ct.int32)
            ok = kp < seqlen
        m, l, acc = _sparse_keys(q, Kc, Vc, KH, VH, NG, BT, seq, kvh, kp, ok, m, l, acc, scale, BS, D, MQ, CK,
                                 HOSTED)
    if MQ > GQA:
        m = ct.extract(m, (0, 0), shape=(GQA, 1))
        l = ct.extract(l, (0, 0), shape=(GQA, 1))
        acc = ct.extract(acc, (0, 0), shape=(GQA, D))
    ct.store(Mo, (i, kvh, sp, 0), tile=m.reshape((1, 1, 1, GQA)))
    ct.store(Lo, (i, kvh, sp, 0), tile=l.reshape((1, 1, 1, GQA)))
    ct.store(Oo, (i, kvh, sp, 0, 0), tile=acc.reshape((1, 1, 1, GQA, D)))


def attention_decode_sparse(q, k_cache, v_cache, gate, out, block_tables, decode_info, lst, cnt, scale, n_decode,
                            group=4, CK=64, host=None):
    """Decode attention over the indexer's selection (lst, cnt from indexer.select; host: as in
    attention_prefill, but read once, so host memory will do); the workspace is allocated here (graph capture
    keeps it in the arena)."""
    T, H, D = q.shape
    Hkv, BS = k_cache.shape[1], k_cache.shape[2]
    GQA = H // Hkv
    chunks = lst.shape[1] * group // CK + 1
    n_splits, per = decode_splits(chunks)
    Bp, Sp = n_decode + (-n_decode) % 16, n_splits + (-n_splits) % 16
    Mo, Lo = DeviceTensor.empty((Bp, Hkv, Sp, GQA), "f32"), DeviceTensor.empty((Bp, Hkv, Sp, GQA), "f32")
    Oo = DeviceTensor.empty((Bp, Hkv, Sp, GQA, D), "f32")
    KH, VH, NG = _host(host, k_cache, v_cache)
    launch(_attn_decode_sparse, (n_decode, Hkv, n_splits), q, k_cache, v_cache, KH, VH, block_tables, decode_info,
           lst, cnt, Mo, Lo, Oo, scale, per, NG, BS, D, GQA, DECODE_MQ, group, CK, host is not None)
    launch(_attn_decode_combine, (n_decode, Hkv), Mo, Lo, Oo, q if gate is None else gate, decode_info, out,
           n_splits, per, BS, D, GQA, gate is not None, NO_WINDOW, True)


def decode_splits(max_blocks: int, per: int = 4):
    """(number of splits, key blocks per split). The size of a split is fixed: if it depended on how many tokens the
    step computes, a token's rounding would too, and so the output on the drafts and on the other requests. Fewer,
    longer splits for more tokens were not faster."""
    return -(-max_blocks // per), per


def gate_view(qkv: DeviceTensor, H, Hkv, D):
    """[T, H, D] strided view of the output gates inside the fused qkv buffer."""
    T, W = qkv.shape
    return qkv.as_strided((T, H, D), (W, 2 * D, 1), offset=D)


PREFILL_BQ = 32   # query rows per prefill tile (callers build tile_info with this)


def attention_prefill(q, k_cache, v_cache, gate, out, block_tables, tile_info, scale, BQ=PREFILL_BQ, n_tiles=None,
                      BK=32, window=None, host=None, tile0=0):
    """tile_info: int32 [NT, 4] = (seq_row, q_start, q_len<=BQ, pos_of_first_q).
    gate: [T, H, D] output gates (sigmoid) or None; window: sliding window length or None.
    tile0: compute n_tiles tiles from this one on.
    host: (keys, values) of the blocks beyond the caches' own; read many times, so they should be on the GPU."""
    T, H, D = q.shape
    Hkv, BS = k_cache.shape[1], k_cache.shape[2]
    assert BS % BK == 0
    KH, VH, NG = _host(host, k_cache, v_cache)
    launch(_attn_prefill, (n_tiles or tile_info.shape[0], H), q, k_cache, v_cache, KH, VH,
           q if gate is None else gate, out, block_tables, tile_info, scale, NG, tile0,
           BQ, BS, D, H // Hkv, BK, gate is not None, window or NO_WINDOW, host is not None)


def attention_prefill_sparse(q, k_cache, v_cache, gate, out, block_tables, tile_info, scale, mask, n_tiles, budget,
                             mask_group=4, host=None, tile0=0, mask_row0=0):
    """attention_prefill where the queries see only some of the keys: the time depends on how many, and hardly on the
    length of the context. mask: u8 [rows, groups] key groups (of mask_group positions) that each query sees, at most
    budget and the last, incomplete one; its first row is query row mask_row0."""
    T, H, D = q.shape
    Hkv, BS = k_cache.shape[1], k_cache.shape[2]
    n = n_tiles * (PREFILL_BQ // SQ)
    cap = pad16(SQ * budget + -(-SQ // mask_group) + 1)      # (SQ positions lie in that many groups)
    at, sees = DeviceTensor.empty((pad16(n), cap), "i32"), DeviceTensor.empty((pad16(n), cap), "i32")
    cnt = DeviceTensor.empty((pad16(n),), "i32")
    launch(_shared_keys, n, mask, block_tables, tile_info, at, sees, cnt, tile0, mask_row0, PREFILL_BQ, SQ, BS,
           mask_group, 1024)
    KH, VH, NG = _host(host, k_cache, v_cache)
    launch(_attn_prefill_sparse, (n, Hkv), q, k_cache, v_cache, KH, VH, q if gate is None else gate, out, tile_info,
           at, sees, cnt, scale, NG, tile0, PREFILL_BQ, SQ, BS, D, H // Hkv, mask_group, NGC, gate is not None,
           host is not None)


def attention_decode(q, k_cache, v_cache, gate, out, block_tables, decode_info, scale, n_decode=None,
                     splits=(1, 0), workspace=None, window=None, mask=None, mask_group=4, host=None):
    """decode_info: int32 [B, 3] = (q_token_row, kv_len, seq_row).

    splits = (n_splits, blocks_per_split); with n_splits > 1 the KV range is split across blocks
    (flash-decoding) using `workspace` = (M [Bp, Hkv, Sp, G], L same, O [Bp, Hkv, Sp, G, D]) f32.
    mask: u8 [T, groups] key groups (of mask_group positions) each token may see, or None (all); host: as in
    attention_decode_sparse.
    """
    T, H, D = q.shape
    Hkv, BS = k_cache.shape[1], k_cache.shape[2]
    n = n_decode or decode_info.shape[0]
    n_splits, per = splits
    win = window or NO_WINDOW
    g = q if gate is None else gate
    mk, sp = (q, False) if mask is None else (mask, True)
    KH, VH, NG = _host(host, k_cache, v_cache)
    if n_splits <= 1:
        launch(_attn_decode, (n, Hkv), q, k_cache, v_cache, KH, VH, g, out,
               block_tables, decode_info, mk, scale, NG, BS, D, H // Hkv, DECODE_MQ, gate is not None, win, sp,
               mask_group, host is not None)
        return
    Mo, Lo, Oo = workspace
    launch(_attn_decode_split, (n, Hkv, n_splits), q, k_cache, v_cache, KH, VH, block_tables, decode_info, mk,
           Mo, Lo, Oo, scale, per, NG, BS, D, H // Hkv, DECODE_MQ, win, sp, mask_group, host is not None)
    launch(_attn_decode_combine, (n, Hkv), Mo, Lo, Oo, g, decode_info, out, n_splits, per,
           BS, D, H // Hkv, gate is not None, win, False)
