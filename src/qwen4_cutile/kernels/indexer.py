"""Qwen4 sparse-attention indexer (QSA): which key groups each query of a full-attention layer sees.

As in Qwen4Reference.select: keys come in groups of G = 4 positions. A query at position p sees the
"complete" groups g < (p + 1) // G, all of them while there are at most `budget` (512 groups = 2048
positions), else the `budget` best by score[g] = sum_h relu(q_h . kg_g) / sqrt(Di) (ties: lower g),
plus the positions of its own incomplete group. q: 4 heads of the indexer projection, RMSNorm + RoPE
at the query position; kg: RMSNorm of the mean of the group's raw keys, RoPE at the group's first
position. Groups go by the place in the sequence, RoPE by the (t, h, w) rotary position, which differs from it
in and after images (model/mrope.py).

Layouts
  iqk      [T, Hi * Di + Di] bf16   indexer projection: Hi query heads, then the raw key
  qi       [T, Hi, Di] bf16          normed + rotated queries
  raw keys [num_blocks, BS, Di] bf16       paged like the KV cache (same block ids)
  kg       [num_blocks, BS / G, Di] bf16   one normed + rotated key per complete group
  scores   [T, NG] f32, mask [T, NG] u8    NG = groups covered by the block table
  tok      [T, 2] int32                    (block table row, position) of every token
"""

import cuda.tile as ct

from qwen4_cutile.kernels.common import pad16, rope_position
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
NEG = -1.0


@ct.function
def _rope(x, POS, t, invf, R: ct.Constant[int], D: ct.Constant[int], RD: ct.Constant[int], SH: ct.Constant[int],
          SW: ct.Constant[int]):
    """Rotate-half M-RoPE on the first RD = D / 2 dims of x [R, D] (f32) at the rotary position POS[t]."""
    p3 = (ct.load(POS, (t, 0), shape=()).astype(ct.float32), ct.load(POS, (t, 1), shape=()).astype(ct.float32),
          ct.load(POS, (t, 2), shape=()).astype(ct.float32))
    half = RD // 2
    fi = ct.arange(RD, dtype=ct.int32).reshape((1, RD)) % half
    ang = rope_position(p3, fi, SH, SW) * ct.gather(invf, fi)
    xr = ct.extract(x, (0, 0), shape=(R, RD))
    lo = ct.extract(x, (0, 0), shape=(R, half))
    hi = ct.extract(x, (0, 1), shape=(R, half))
    rest = ct.extract(x, (0, 1), shape=(R, RD))
    out = xr * ct.cos(ang) + ct.cat((-hi, lo), axis=1) * ct.sin(ang)
    return ct.cat((out, rest), axis=1)


@ct.kernel
def _indexer_store(IQK, POS, SLOTS, QW, invf, Qi, IK, IKH, eps: float, NG: int, Hi: ct.Constant[int],
                   Di: ct.Constant[int], RD: ct.Constant[int], BS: ct.Constant[int], SH: ct.Constant[int],
                   SW: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """One block per token: qi = rope(rmsnorm(q)) for every head; the raw key into the paged
    cache (HOSTED: blocks from NG on are in IKH, as in kernels/attention.py)."""
    t = ct.bid(0)
    q = ct.load(IQK, (t, 0), shape=(1, Hi * Di)).reshape((Hi, Di)).astype(ct.float32)
    w = ct.load(QW, (0,), shape=(Di,)).astype(ct.float32).reshape((1, Di))
    q = (q * ct.rsqrt(ct.sum(q * q, axis=1, keepdims=True) / Di + eps) * (1.0 + w))
    q = q.astype(ct.bfloat16).astype(ct.float32)
    ct.store(Qi, (t, 0, 0), tile=_rope(q, POS, t, invf, Hi, Di, RD, SH, SW).reshape((1, Hi, Di)).astype(Qi.dtype))
    slot = ct.load(SLOTS, (t,), shape=())
    k = ct.load(IQK, (t, Hi), shape=(1, Di))   # column tile Hi of width Di: the raw key
    blk = slot // BS
    near = True
    if HOSTED:
        near = blk < NG
        if blk >= NG:
            ct.store(IKH, (blk - NG, slot % BS, 0), tile=k.reshape((1, 1, Di)))
    if near:
        ct.store(IK, (blk, slot % BS, 0), tile=k.reshape((1, 1, Di)))


@ct.kernel
def _indexer_group(GPOS, SLOTS, IK, IKH, KW, invf, KG, eps: float, NG: int, Di: ct.Constant[int],
                   RD: ct.Constant[int], BS: ct.Constant[int], G: ct.Constant[int], SH: ct.Constant[int],
                   SW: ct.Constant[int], HOSTED: ct.Constant[bool]):
    """One block per token; the last token of a group writes its key: rope(rmsnorm(mean of the group's G raw keys))
    at the rotary position of the group's first token, GPOS[t]. A group's positions share a cache block
    (BS % G == 0), so the slot tells which token is the last."""
    t = ct.bid(0)
    slot = ct.load(SLOTS, (t,), shape=())
    blk, off = slot // BS, slot % BS
    if off % G == G - 1:
        if HOSTED:
            if blk < NG:
                raw = ct.load(IK, (blk, off // G, 0), shape=(1, G, Di))
            else:
                raw = ct.load(IKH, (blk - NG, off // G, 0), shape=(1, G, Di))
        else:
            raw = ct.load(IK, (blk, off // G, 0), shape=(1, G, Di))
        k = raw.reshape((G, Di)).astype(ct.float32)
        k = ct.sum(k, axis=0, keepdims=True) * (1.0 / G)
        w = ct.load(KW, (0,), shape=(Di,)).astype(ct.float32).reshape((1, Di))
        k = k * ct.rsqrt(ct.sum(k * k, axis=1, keepdims=True) / Di + eps) * (1.0 + w)
        k = k.astype(ct.bfloat16).astype(ct.float32)
        k = _rope(k, GPOS, t, invf, 1, Di, RD, SH, SW)
        ct.store(KG, (blk, off // G, 0), tile=k.reshape((1, 1, Di)).astype(KG.dtype))


@ct.kernel
def _indexer_scores(Qi, KG, BT, TOK, DI, SC, scale: float, nblk: int, d0: int, r0: int, Hi: ct.Constant[int], Di: ct.Constant[int],
                    GB: ct.Constant[int], MQ: ct.Constant[int], BPB: ct.Constant[int], G: ct.Constant[int]):
    """Decode tokens. Block (i, c): token t = DI[d0 + i, 0] (row t - r0 of SC) against the complete groups of cache blocks
    [c * BPB, (c + 1) * BPB) of its sequence (GB groups per block); NEG for groups not complete at it."""
    t = ct.load(DI, (d0 + ct.bid(0), 0), shape=())
    c = ct.bid(1)
    seq = ct.load(TOK, (t, 0), shape=())
    p = ct.load(TOK, (t, 1), shape=())
    complete = (p + 1) // G
    q = ct.load(Qi, (t, 0, 0), shape=(1, Hi, Di)).reshape((Hi, Di))
    q = ct.cat((q, ct.zeros((Hi, Di), q.dtype)), axis=0)          # Hi = 4 heads -> MQ = 16 rows
    q = ct.cat((q, ct.zeros((2 * Hi, Di), q.dtype)), axis=0)
    for j in range(BPB):
        b = c * BPB + j
        if b < nblk:
            g0 = b * GB
            if g0 < complete:
                blk = ct.load(BT, (seq, b), shape=())
                k = ct.load(KG, (blk, 0, 0), shape=(1, GB, Di)).reshape((GB, Di))
                s = ct.mma(q, ct.transpose(k), ct.zeros((MQ, GB), ct.float32))
                s = ct.sum(ct.maximum(ct.extract(s, (0, 0), shape=(Hi, GB)), 0.0), axis=0, keepdims=True) * scale
                g = g0 + ct.arange(GB, dtype=ct.int32).reshape((1, GB))
                ct.store(SC, (t - r0, b), tile=ct.where(g < complete, s, NEG))
            else:
                ct.store(SC, (t - r0, b), tile=ct.full((1, GB), NEG, ct.float32))


@ct.kernel
def _indexer_scores_tiles(Qi, KG, BT, TI, SC, scale: float, t0: int, r0: int, Hi: ct.Constant[int], Di: ct.Constant[int],
                          GB: ct.Constant[int], BQ: ct.Constant[int], G: ct.Constant[int]):
    """Prefill tiles (rows of one sequence, as attention's tile_info). Block (tile, c): the BQ queries of
    tile t0 + tile (rows from r0 on of SC) x Hi heads against the groups of cache blocks 4c .. 4c + 3 (4 * GB = 64 groups), one GEMM."""
    ti = t0 + ct.bid(0)
    c = ct.bid(1)
    seq = ct.load(TI, (ti, 0), shape=())
    q0 = ct.load(TI, (ti, 1), shape=())
    qlen = ct.load(TI, (ti, 2), shape=())
    pos0 = ct.load(TI, (ti, 3), shape=())
    NC = 4 * GB
    SCs = SC.slice(0, q0 - r0, q0 - r0 + qlen)
    if c * NC < (pos0 + qlen) // G:     # some group of the chunk complete at the tile's last query
        Qs = Qi.slice(0, q0, q0 + qlen)
        q = ct.load(Qs, (0, 0, 0), shape=(BQ, Hi, Di), padding_mode=ZERO).reshape((BQ * Hi, Di))
        k0 = ct.load(KG, (ct.load(BT, (seq, 4 * c), shape=()), 0, 0), shape=(1, GB, Di)).reshape((GB, Di))
        k1 = ct.load(KG, (ct.load(BT, (seq, 4 * c + 1), shape=()), 0, 0), shape=(1, GB, Di)).reshape((GB, Di))
        k2 = ct.load(KG, (ct.load(BT, (seq, 4 * c + 2), shape=()), 0, 0), shape=(1, GB, Di)).reshape((GB, Di))
        k3 = ct.load(KG, (ct.load(BT, (seq, 4 * c + 3), shape=()), 0, 0), shape=(1, GB, Di)).reshape((GB, Di))
        k = ct.cat((ct.cat((k0, k1), axis=0), ct.cat((k2, k3), axis=0)), axis=0)
        s = ct.mma(q, ct.transpose(k), ct.zeros((BQ * Hi, NC), ct.float32))
        s = ct.sum(ct.maximum(s, 0.0).reshape((BQ, Hi, NC)), axis=1) * scale
        qpos = (pos0 + ct.arange(BQ, dtype=ct.int32)).reshape((BQ, 1))
        g = (c * NC + ct.arange(NC, dtype=ct.int32)).reshape((1, NC))
        ct.store(SCs, (0, c), tile=ct.where(g < (qpos + 1) // G, s, NEG))
    else:
        ct.store(SCs, (0, c), tile=ct.full((BQ, NC), NEG, ct.float32))


@ct.function
def _score_bits(SC, r, c, complete, BC: ct.Constant[int]):
    """Scores of groups [c * BC, (c + 1) * BC) of row r as int bits; -1 for groups that are not complete."""
    g = c * BC + ct.arange(BC, dtype=ct.int32).reshape((1, BC))
    bits = ct.bitcast(ct.load(SC, (r, c), shape=(1, BC), padding_mode=ZERO), ct.int32)
    return ct.where(g < complete, bits, -1)


@ct.kernel
def _indexer_select(SC, TOK, MASK, LIST, CNT, CAND, budget: int, r0: int, m0: int, NG: int, BC: ct.Constant[int],
                    G: ct.Constant[int], CAP: ct.Constant[int], W: ct.Constant[int]):
    """One block per token t = r0 + block (row `block` of SC and CAND, row t - m0 of MASK): mask[g] = 1 for the selected complete
    groups and every group from the token's own incomplete one on (attention masks positions after the token
    itself); the selected complete groups also as a list (LIST[t, :CNT[t]], ascending) for decode attention.

    The budget-th largest score is searched on the scores' bits (scores >= 0 sort like them), W thresholds
    per pass. It lies within two octaves of the largest score, so the first pass tries quarter octaves below
    that. Once at most CAP scores are left above the lower bound, they are gathered and searched alone:
    about 4 passes over the scores instead of the 33 of a plain bisection."""
    r = ct.bid(0)
    t = r0 + r
    p = ct.load(TOK, (t, 1), shape=())
    complete = (p + 1) // G
    ct.store(CNT, (t,), tile=ct.minimum(complete, budget))
    nt = (NG + BC - 1) // BC
    nc = (complete + BC - 1) // BC
    one = ct.arange(BC, dtype=ct.int32).reshape((1, BC))
    if complete <= budget:
        ones = ct.full((1, BC), 1, ct.uint8)
        for c in range(nt):
            ct.store(MASK, (t - m0, c), tile=ones)
        for c in range(nc):
            g = c * BC + one
            ct.scatter(LIST, (t, g), g, mask=g < complete)
    else:
        top = 0
        for c in range(nc):
            top = ct.maximum(top, ct.max(_score_bits(SC, r, c, complete, BC)))
        lo = 0             # nlo >= budget scores are >= lo, fewer than budget are >= hi
        nlo = complete
        hi = top + 1
        step = 1 << 21     # a quarter octave
        k = ct.arange(W, dtype=ct.int32).reshape((1, W))
        while (nlo > CAP) & (hi - lo > 1):
            th = ct.maximum(hi - (k + 1) * step, lo)
            cnt = ct.zeros((1, W), ct.int32)
            for c in range(nc):
                bits = _score_bits(SC, r, c, complete, BC).reshape((BC, 1))
                cnt = cnt + ct.sum(ct.where(bits >= th, 1, 0), axis=0, keepdims=True)
            enough = cnt >= budget
            nlo = ct.min(ct.where(enough, cnt, nlo))
            new_lo = ct.max(ct.where(enough, th, lo))
            hi = ct.min(ct.where(enough, hi, th))
            lo = new_lo
            step = ct.maximum((hi - lo + W - 1) // W, 1)
        if nlo <= CAP:
            n = 0
            for c in range(nc):
                sel = _score_bits(SC, r, c, complete, BC) >= lo
                si = ct.where(sel, 1, 0)
                ct.scatter(CAND, (r, ct.cumsum(si, axis=1) + n - 1), c * BC + one, mask=sel)
                n = n + ct.sum(si)
            real = ct.arange(CAP, dtype=ct.int32).reshape((1, CAP)) < n
            g = ct.where(real, ct.load(CAND, (r, 0), shape=(1, CAP)), 0)
            bits = ct.where(real, ct.bitcast(ct.gather(SC, (r, g)), ct.int32), -1)
            while hi - lo > 1:
                mid = lo + (hi - lo) // 2
                if ct.sum(ct.where(bits >= mid, 1, 0)) >= budget:
                    lo = mid
                else:
                    hi = mid
            need = budget - ct.sum(ct.where(bits > lo, 1, 0))   # of the groups scoring exactly lo, the first `need`
            eq = bits == lo
            sel = (bits > lo) | (eq & (ct.cumsum(ct.where(eq, 1, 0), axis=1) <= need))
            for c in range(nt):
                ct.store(MASK, (t - m0, c), tile=ct.where(c * BC + one >= complete, 1, 0).astype(ct.uint8))
            ct.scatter(MASK, (t - m0, g), ct.full((1, CAP), 1, ct.uint8), mask=sel)
            ct.scatter(LIST, (t, ct.cumsum(ct.where(sel, 1, 0), axis=1) - 1), g, mask=sel)
        else:              # more than CAP groups score within one bit pattern of the threshold: ties at lo
            gt = 0
            for c in range(nc):
                gt = gt + ct.sum(ct.where(_score_bits(SC, r, c, complete, BC) > lo, 1, 0))
            need = budget - gt
            seen = 0
            nsel = 0
            for c in range(nt):
                bits = _score_bits(SC, r, c, complete, BC)
                eq = ct.where(bits == lo, 1, 0)
                sel = (bits > lo) | ((eq > 0) & (ct.cumsum(eq, axis=1) + seen <= need))
                g = c * BC + one
                ct.store(MASK, (t - m0, c), tile=ct.where(sel | (g >= complete), 1, 0).astype(ct.uint8))
                si = ct.where(sel, 1, 0)
                ct.scatter(LIST, (t, ct.cumsum(si, axis=1) + nsel - 1), g, mask=sel)
                seen = seen + ct.sum(eq)
                nsel = nsel + ct.sum(si)


def store_keys(iqk, positions, group_positions, slot_mapping, q_norm, k_norm, inv_freq, qi, raw_keys, group_keys, eps, Hi,
               Di, RD, n_tokens, G=4, mrope_section=(11, 11, 10), host=None):
    """Normed + rotated queries into qi; raw keys into the cache; the key of every group a token
    completes. positions, group_positions: int32 [T, 3] (t, h, w) rotary positions of each token, and of the first
    token of its group. host: raw keys of the blocks beyond raw_keys' own (group_keys has all blocks), or None."""
    BS = raw_keys.shape[1]
    assert BS % G == 0
    section = 3 * mrope_section[1], 3 * mrope_section[2]
    tier = (raw_keys if host is None else host, eps, raw_keys.shape[0])
    launch(_indexer_store, n_tokens, iqk, positions, slot_mapping, q_norm, inv_freq, qi, raw_keys, *tier, Hi, Di, RD,
           BS, *section, host is not None)
    launch(_indexer_group, n_tokens, group_positions, slot_mapping, raw_keys, tier[0], k_norm, inv_freq, group_keys,
           *tier[1:], Di, RD, BS, G, *section, host is not None)


def select(qi, group_keys, block_tables, tok, n_tokens, budget, Di, G=4, prefill_tiles=None, n_tiles=0,
           decode_info=None, n_decode=0, BQ=32, BPB=8, BC=1024, CAP=1024, W=8, parts=None,
           mask_rows=None, out=None):
    """-> (mask [T, NG] u8 (NG: groups of the block table's width), list [T, budget] i32, count [T] i32):
    see the module docstring and _indexer_select.
    Every token is a row of a prefill tile (prefill_tiles: attention's tile_info, BQ rows) or of
    decode_info (column 0: its row).
    parts: row ranges to select for one after the other, which bounds the memory of the scores (default: all
    rows at once): (first row, rows, first tile, tiles, first decode entry, decode entries) each.
    mask_rows: rows of the mask, of which the first is the first part's first row (default: T); out: (list, count)
    to write to, for a step whose rows are selected in several calls."""
    T, Hi, _ = qi.shape
    nblk = block_tables.shape[1]
    GB = group_keys.shape[1]
    NG = nblk * GB
    assert nblk % 4 == 0 and CAP >= budget, (nblk, CAP, budget)
    parts = parts or [(0, n_tokens, 0, n_tiles, 0, n_decode)]
    rows = pad16(max(p[1] for p in parts))
    sc = DeviceTensor.empty((rows, NG), "f32")
    cand = DeviceTensor.empty((rows, CAP), "i32")
    mask = DeviceTensor.empty((pad16(mask_rows or T), NG), "u8")
    lst, cnt = out or (DeviceTensor.empty((T, budget), "i32"), DeviceTensor.empty((T,), "i32"))
    m0 = parts[0][0]
    for r0, nr, t0, nt, d0, nd in parts:
        if nt:
            launch(_indexer_scores_tiles, (nt, nblk // 4), qi, group_keys, block_tables, prefill_tiles, sc,
                   Di ** -0.5, t0, r0, Hi, Di, GB, BQ, G)
        if nd:
            launch(_indexer_scores, (nd, -(-nblk // BPB)), qi, group_keys, block_tables, tok, decode_info, sc,
                   Di ** -0.5, nblk, d0, r0, Hi, Di, GB, 16, BPB, G)
        launch(_indexer_select, nr, sc, tok, mask, lst, cnt, cand, budget, r0, m0, NG, BC, G, CAP, W)
    return mask, lst, cnt
