"""Token sampling on GPU.

Per row: optional presence/frequency penalties, temperature, top-k / top-p
filtering (threshold found by bisection, so no sort), then the Gumbel-max trick
(argmax(l/T + Gumbel noise) is a sample from softmax(l/T)). temperature <= 0
means greedy.
"""

import cuda.tile as ct

from qwen4_cutile.runtime.device import launch

NEG = -3.0e38
BISECT_STEPS = 24
WINDOW = 30.0   # tokens more than e^-30 below the max are ignored by top-k/top-p search


@ct.function
def _hash_uniform(idx, seed):
    """Stateless uniform(0,1) from (index, seed): murmur3 finalizer on uint32."""
    x = idx.astype(ct.uint32) ^ seed
    x = ct.wrapping_mul(x ^ (x >> 16), ct.astile(0x85EBCA6B, dtype=ct.uint32))
    x = ct.wrapping_mul(x ^ (x >> 13), ct.astile(0xC2B2AE35, dtype=ct.uint32))
    x = x ^ (x >> 16)
    return ((x >> 8).astype(ct.float32) + 0.5) * (1.0 / 16777216.0)


@ct.kernel
def _sample(L, temps, top_ps, top_ks, seeds, Out, V: int, BV: ct.Constant[int]):
    i = ct.bid(0)
    temp = ct.load(temps, (i,), shape=())
    top_p = ct.load(top_ps, (i,), shape=())
    top_k = ct.load(top_ks, (i,), shape=())
    seed = ct.load(seeds, (i,), shape=()).astype(ct.uint32)
    inv_t = ct.where(temp > 0.0, 1.0 / ct.maximum(temp, 1e-6), 1.0)
    nchunks = (V + BV - 1) // BV
    ar = ct.arange(BV, dtype=ct.int32).reshape((1, BV))

    # threshold for top-k / top-p (in scaled-logit space); NEG = no filtering
    thresh = ct.full((1,), NEG, ct.float32)
    if temp > 0.0 and (top_p < 1.0 or top_k > 0):
        m = ct.full((1,), NEG, ct.float32)
        for c in range(nchunks):
            l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO) * inv_t
            l = ct.where(c * BV + ar < V, l, NEG)
            m = ct.maximum(m, ct.max(l, axis=1))
        total = ct.zeros((1,), ct.float32)
        for c in range(nchunks):
            l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO) * inv_t
            l = ct.where(c * BV + ar < V, l, NEG)
            total = total + ct.sum(ct.exp(l - m), axis=1)
        k_eff = ct.where(top_k > 0, top_k, V + 1)
        lo = m - WINDOW   # condition holds (kept set big enough)
        hi = m            # tightest possible threshold
        for _ in range(BISECT_STEPS):
            mid = (lo + hi) * 0.5
            cnt = ct.zeros((1,), ct.float32)
            mass = ct.zeros((1,), ct.float32)
            for c in range(nchunks):
                l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO) * inv_t
                l = ct.where(c * BV + ar < V, l, NEG)
                keep = l >= mid
                cnt = cnt + ct.sum(ct.where(keep, 1.0, 0.0), axis=1)
                mass = mass + ct.sum(ct.where(keep, ct.exp(l - m), 0.0), axis=1)
            ok = (cnt >= k_eff.astype(ct.float32)) | (mass >= top_p * total)
            lo = ct.where(ok, mid, lo)
            hi = ct.where(ok, hi, mid)
        thresh = lo

    best = ct.full((1,), NEG, ct.float32)
    best_idx = ct.zeros((1,), ct.int32)
    for c in range(nchunks):
        idx = c * BV + ar
        l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO) * inv_t
        valid = (idx < V) & (l >= thresh)
        if temp > 0.0:
            l = l - ct.log(-ct.log(_hash_uniform(idx, seed)))
        l = ct.where(valid, l, NEG)
        cm = ct.max(l, axis=1)
        ca = ct.argmax(l, axis=1).astype(ct.int32) + c * BV
        upd = cm > best
        best = ct.where(upd, cm, best)
        best_idx = ct.where(upd, ca, best_idx)
    ct.store(Out, (i,), tile=best_idx)


def sample(logits, temperatures, top_ps, top_ks, seeds, out, n_rows=None):
    """logits [B, V] f32; temperatures/top_ps [B] f32; top_ks/seeds [B] i32 -> out [B] i32.
    temperature <= 0: greedy. top_p >= 1 and top_k <= 0 disable filtering."""
    B, V = logits.shape
    launch(_sample, n_rows or B, logits, temperatures, top_ps, top_ks, seeds, out, V, 4096)
    return out


@ct.kernel
def _penalties(L, ids, counts, rows, pres, freq, BU: ct.Constant[int]):
    """logits[row, id] -= presence + frequency * count for each (row, id, count) entry."""
    c = ct.bid(0)
    tok = ct.load(ids, (c,), shape=(BU,), padding_mode=ct.PaddingMode.ZERO)
    cnt = ct.load(counts, (c,), shape=(BU,), padding_mode=ct.PaddingMode.ZERO).astype(ct.float32)
    row = ct.load(rows, (c,), shape=(BU,), padding_mode=ct.PaddingMode.ZERO)
    p = ct.gather(pres, row)
    f = ct.gather(freq, row)
    valid = cnt > 0.0
    cur = ct.gather(L, (row, tok), mask=valid)
    ct.scatter(L, (row, tok), cur - (p + f * cnt), mask=valid)


def apply_penalties(logits, ids, counts, rows, presence, frequency):
    """Sparse penalties: ids/counts/rows int32 [N] (unique (row, id) pairs); presence/frequency f32 [B]."""
    BU = 256
    n = ids.shape[0]
    launch(_penalties, ct.cdiv(n, BU), logits, ids, counts, rows, presence, frequency, BU)


MAX_TOP_LOGPROBS = 20
TOP_COLS = 32  # padded column count of the top-logprob outputs


@ct.kernel
def _logprobs(L, toks, LP, TI, TL, K: int, V: int, BV: ct.Constant[int]):
    """Raw log-softmax stats for row i: logprob of toks[i] and the K most likely tokens."""
    i = ct.bid(0)
    nchunks = (V + BV - 1) // BV
    ar = ct.arange(BV, dtype=ct.int32).reshape((1, BV))
    m = ct.full((1,), NEG, ct.float32)
    for c in range(nchunks):
        l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO)
        m = ct.maximum(m, ct.max(ct.where(c * BV + ar < V, l, NEG), axis=1))
    s = ct.zeros((1,), ct.float32)
    for c in range(nchunks):
        l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO)
        s = s + ct.sum(ct.where(c * BV + ar < V, ct.exp(l - m), 0.0), axis=1)
    lse = m + ct.log(s)
    tok = ct.load(toks, (i,), shape=())
    ct.store(LP, (i,), tile=ct.gather(L, (i, tok)).reshape((1,)) - lse)

    # top-K by repeated "largest value strictly after the previous one" (ties broken by index)
    prev_v = ct.full((1, 1), 3.0e38, ct.float32)
    prev_i = ct.full((1, 1), -1, ct.int32)
    for j in range(K):
        best = ct.full((1,), NEG, ct.float32)
        best_i = ct.zeros((1,), ct.int32)
        for c in range(nchunks):
            idx = c * BV + ar
            l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO)
            ok = (idx < V) & ((l < prev_v) | ((l == prev_v) & (idx > prev_i)))
            l = ct.where(ok, l, NEG)
            cm = ct.max(l, axis=1)
            ca = ct.argmax(l, axis=1).astype(ct.int32) + c * BV
            upd = cm > best
            best = ct.where(upd, cm, best)
            best_i = ct.where(upd, ca, best_i)
        ct.store(TI, (i, j), tile=best_i.reshape((1, 1)))
        ct.store(TL, (i, j), tile=(best - lse).reshape((1, 1)))
        prev_v = best.reshape((1, 1))
        prev_i = best_i.reshape((1, 1))


def logprobs(logits, tokens, k, out_lp, out_top_ids, out_top_lp, n_rows=None):
    """logits [P, V] f32 (raw), tokens [P] i32 -> out_lp [P] f32, out_top_* [P, TOP_COLS] (first k valid)."""
    P, V = logits.shape
    launch(_logprobs, n_rows or P, logits, tokens, out_lp, out_top_ids, out_top_lp, int(k), V, 4096)
