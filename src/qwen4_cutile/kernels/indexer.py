"""Qwen4 sparse-attention indexer (QSA): which key groups each query of a full-attention layer sees.

As in Qwen4Reference.select: keys come in groups of G = 4 positions. A query at position p sees the
"complete" groups g < (p + 1) // G, all of them while there are at most `budget` (512 groups = 2048
positions), else the `budget` best by score[g] = sum_h relu(q_h . kg_g) / sqrt(Di) (ties: lower g),
plus the positions of its own incomplete group. q: 4 heads of the indexer projection, RMSNorm + RoPE
at the query position; kg: RMSNorm of the mean of the group's raw keys, RoPE at the group's first
position.

Layouts
  iqk      [T, Hi * Di + Di] bf16   indexer projection: Hi query heads, then the raw key
  qi       [T, Hi, Di] bf16          normed + rotated queries
  raw keys [num_blocks, BS, Di] bf16       paged like the KV cache (same block ids)
  kg       [num_blocks, BS / G, Di] bf16   one normed + rotated key per complete group
  scores   [T, NG] f32, mask [T, NG] u8    NG = groups covered by the block table
  tok      [T, 2] int32                    (block table row, position) of every token
"""

import cuda.tile as ct

from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
NEG = -1.0


@ct.function
def _rope(x, p, invf, R: ct.Constant[int], D: ct.Constant[int], RD: ct.Constant[int]):
    """Rotate-half RoPE on the first RD = D / 2 dims of x [R, D] (f32) at position p."""
    half = RD // 2
    fi = ct.arange(RD, dtype=ct.int32).reshape((1, RD)) % half
    ang = p * ct.gather(invf, fi)
    xr = ct.extract(x, (0, 0), shape=(R, RD))
    lo = ct.extract(x, (0, 0), shape=(R, half))
    hi = ct.extract(x, (0, 1), shape=(R, half))
    rest = ct.extract(x, (0, 1), shape=(R, RD))
    out = xr * ct.cos(ang) + ct.cat((-hi, lo), axis=1) * ct.sin(ang)
    return ct.cat((out, rest), axis=1)


@ct.kernel
def _indexer_store(IQK, POS, SLOTS, QW, invf, Qi, IK, eps: float, Hi: ct.Constant[int], Di: ct.Constant[int],
                   RD: ct.Constant[int], BS: ct.Constant[int]):
    """One block per token: qi = rope(rmsnorm(q)) for every head; the raw key into the paged cache."""
    t = ct.bid(0)
    p = ct.load(POS, (t, 0), shape=())
    q = ct.load(IQK, (t, 0), shape=(1, Hi * Di)).reshape((Hi, Di)).astype(ct.float32)
    w = ct.load(QW, (0,), shape=(Di,)).astype(ct.float32).reshape((1, Di))
    q = (q * ct.rsqrt(ct.sum(q * q, axis=1, keepdims=True) / Di + eps) * (1.0 + w))
    q = q.astype(ct.bfloat16).astype(ct.float32)
    ct.store(Qi, (t, 0, 0), tile=_rope(q, p, invf, Hi, Di, RD).reshape((1, Hi, Di)).astype(Qi.dtype))
    slot = ct.load(SLOTS, (t,), shape=())
    k = ct.load(IQK, (t, Hi), shape=(1, Di))   # column tile Hi of width Di: the raw key
    ct.store(IK, (slot // BS, slot % BS, 0), tile=k.reshape((1, 1, Di)))


@ct.kernel
def _indexer_group(POS, SLOTS, IK, KW, invf, KG, eps: float, Di: ct.Constant[int], RD: ct.Constant[int],
                   BS: ct.Constant[int], G: ct.Constant[int]):
    """One block per token; the token that completes a group (position % G == G - 1) writes its key:
    rope(rmsnorm(mean of the group's G raw keys)) at the group's first position. A group's positions
    share a cache block (BS % G == 0)."""
    t = ct.bid(0)
    p = ct.load(POS, (t, 0), shape=())
    if p % G == G - 1:
        slot = ct.load(SLOTS, (t,), shape=())
        blk, off = slot // BS, slot % BS
        k = ct.load(IK, (blk, off // G, 0), shape=(1, G, Di)).reshape((G, Di)).astype(ct.float32)
        k = ct.sum(k, axis=0, keepdims=True) * (1.0 / G)
        w = ct.load(KW, (0,), shape=(Di,)).astype(ct.float32).reshape((1, Di))
        k = k * ct.rsqrt(ct.sum(k * k, axis=1, keepdims=True) / Di + eps) * (1.0 + w)
        k = k.astype(ct.bfloat16).astype(ct.float32)
        k = _rope(k, p - (G - 1), invf, 1, Di, RD)
        ct.store(KG, (blk, off // G, 0), tile=k.reshape((1, 1, Di)).astype(KG.dtype))


@ct.kernel
def _indexer_scores(Qi, KG, BT, TOK, DI, SC, scale: float, nblk: int, Hi: ct.Constant[int], Di: ct.Constant[int],
                    GB: ct.Constant[int], MQ: ct.Constant[int], BPB: ct.Constant[int], G: ct.Constant[int]):
    """Decode tokens. Block (i, c): token t = DI[i, 0] against the complete groups of cache blocks
    [c * BPB, (c + 1) * BPB) of its sequence (GB groups per block); NEG for groups not complete at it."""
    t = ct.load(DI, (ct.bid(0), 0), shape=())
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
                ct.store(SC, (t, b), tile=ct.where(g < complete, s, NEG))
            else:
                ct.store(SC, (t, b), tile=ct.full((1, GB), NEG, ct.float32))


@ct.kernel
def _indexer_scores_tiles(Qi, KG, BT, TI, SC, scale: float, Hi: ct.Constant[int], Di: ct.Constant[int],
                          GB: ct.Constant[int], BQ: ct.Constant[int], G: ct.Constant[int]):
    """Prefill tiles (rows of one sequence, as attention's tile_info). Block (tile, c): the tile's BQ
    queries x Hi heads against the groups of cache blocks 4c .. 4c + 3 (4 * GB = 64 groups), one GEMM."""
    ti = ct.bid(0)
    c = ct.bid(1)
    seq = ct.load(TI, (ti, 0), shape=())
    q0 = ct.load(TI, (ti, 1), shape=())
    qlen = ct.load(TI, (ti, 2), shape=())
    pos0 = ct.load(TI, (ti, 3), shape=())
    NC = 4 * GB
    SCs = SC.slice(0, q0, q0 + qlen)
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


@ct.kernel
def _indexer_select(SC, TOK, MASK, LIST, CNT, budget: int, NT: ct.Constant[int], BC: ct.Constant[int],
                    G: ct.Constant[int]):
    """One block per token: mask[g] = 1 for the selected complete groups and every group from the
    token's own incomplete one on (attention masks positions after the token itself); the selected
    complete groups also as a list (LIST[t, :CNT[t]], ascending) for decode attention."""
    t = ct.bid(0)
    p = ct.load(TOK, (t, 1), shape=())
    complete = (p + 1) // G
    ones = ct.full((1, BC), 1, ct.uint8)
    ct.store(CNT, (t,), tile=ct.minimum(complete, budget))
    if complete <= budget:
        for c in range(NT):
            ct.store(MASK, (t, c), tile=ones)
            g = c * BC + ct.arange(BC, dtype=ct.int32).reshape((1, BC))
            ct.scatter(LIST, (t, g), g, mask=g < complete)
    else:
        # the budget-th largest score: bisection on the int bits (scores >= 0 sort like their bits)
        lo = 0
        hi = 0x7F800000
        for it in range(31):
            mid = lo + (hi - lo + 1) // 2
            cnt = 0
            for c in range(NT):
                bits = ct.bitcast(ct.load(SC, (t, c), shape=(1, BC)), ct.int32)
                cnt = cnt + ct.sum(ct.where(bits >= mid, 1, 0))
            if cnt >= budget:
                lo = mid
            else:
                hi = mid - 1
        thr = lo
        gt = 0
        for c in range(NT):
            bits = ct.bitcast(ct.load(SC, (t, c), shape=(1, BC)), ct.int32)
            gt = gt + ct.sum(ct.where(bits > thr, 1, 0))
        need = budget - gt     # of the groups scoring exactly thr, the first `need`
        seen = 0
        nsel = 0
        for c in range(NT):
            bits = ct.bitcast(ct.load(SC, (t, c), shape=(1, BC)), ct.int32)
            eq = ct.where(bits == thr, 1, 0)
            rank = ct.cumsum(eq, axis=1) + seen
            g = c * BC + ct.arange(BC, dtype=ct.int32).reshape((1, BC))
            sel = (bits > thr) | ((eq > 0) & (rank <= need))    # scores of incomplete groups are < 0
            ct.store(MASK, (t, c), tile=ct.where(sel | (g >= complete), 1, 0).astype(ct.uint8))
            si = ct.where(sel, 1, 0)
            ct.scatter(LIST, (t, ct.cumsum(si, axis=1) + nsel - 1), g, mask=sel)
            seen = seen + ct.sum(eq)
            nsel = nsel + ct.sum(si)


def store_keys(iqk, positions, slot_mapping, q_norm, k_norm, inv_freq, qi, raw_keys, group_keys, eps, Hi, Di, RD,
               n_tokens, G=4):
    """Normed + rotated queries into qi; raw keys into the cache; the key of every group a token completes."""
    BS = raw_keys.shape[1]
    launch(_indexer_store, n_tokens, iqk, positions, slot_mapping, q_norm, inv_freq, qi, raw_keys, eps, Hi, Di, RD,
           BS)
    launch(_indexer_group, n_tokens, positions, slot_mapping, raw_keys, k_norm, inv_freq, group_keys, eps, Di, RD,
           BS, G)


def select(qi, group_keys, block_tables, tok, n_tokens, budget, Di, G=4, prefill_tiles=None, n_tiles=0,
           decode_info=None, n_decode=0, BQ=32, BPB=8, BC=256):
    """-> (mask [T, NG] u8 (NG: groups of the block table's width), list [T, budget] i32, count [T] i32):
    see the module docstring and _indexer_select.
    Every token is a row of a prefill tile (prefill_tiles: attention's tile_info, BQ rows) or of
    decode_info (column 0: its row)."""
    T, Hi, _ = qi.shape
    nblk = block_tables.shape[1]
    GB = group_keys.shape[1]
    NG = nblk * GB
    assert NG % BC == 0 and nblk % 4 == 0, (NG, BC)
    sc = DeviceTensor.empty((T, NG), "f32")
    mask = DeviceTensor.empty((T, NG), "u8")
    lst = DeviceTensor.empty((T, budget), "i32")
    cnt = DeviceTensor.empty((T,), "i32")
    if n_tiles:
        launch(_indexer_scores_tiles, (n_tiles, nblk // 4), qi, group_keys, block_tables, prefill_tiles, sc,
               Di ** -0.5, Hi, Di, GB, BQ, G)
    if n_decode:
        launch(_indexer_scores, (n_decode, -(-nblk // BPB)), qi, group_keys, block_tables, tok, decode_info, sc,
               Di ** -0.5, nblk, Hi, Di, GB, 16, BPB, G)
    launch(_indexer_select, n_tokens, sc, tok, mask, lst, cnt, budget, NG // BC, BC, G)
    return mask, lst, cnt


def compile_select(max_blocks, budget, BS=64, G=4, BC=256):
    """Compile _indexer_select for every context length up to max_blocks blocks. The number of chunks is a
    constant of the kernel (as an argument it is 10-25% slower), so each 1024 tokens of context have their own."""
    tok = DeviceTensor.zeros((16, 2), "i32")
    for nblk in range(16, max_blocks + 1, 16):
        NG = nblk * (BS // G)
        launch(_indexer_select, 1, DeviceTensor.zeros((16, NG), "f32"), tok, DeviceTensor.empty((16, NG), "u8"),
               DeviceTensor.empty((16, budget), "i32"), DeviceTensor.empty((16,), "i32"), budget, NG // BC, BC, G)
