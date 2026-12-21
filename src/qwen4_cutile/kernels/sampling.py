"""Token sampling on GPU.

Per row: optional presence/frequency penalties, temperature, top-k / top-p
filtering (threshold found by bisection, so no sort), then the Gumbel-max trick
(argmax(l/T + Gumbel noise) is a sample from softmax(l/T)). temperature <= 0
means greedy. sample() runs in two stages, so a row is not left to one block
(see _sample_finish).
"""

import cuda.tile as ct

from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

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


@ct.function
def _row_params(temps, top_ps, top_ks, seeds, i):
    temp = ct.load(temps, (i,), shape=())
    top_p = ct.load(top_ps, (i,), shape=())
    top_k = ct.load(top_ks, (i,), shape=())
    seed = ct.load(seeds, (i,), shape=()).astype(ct.uint32)
    inv_t = ct.where(temp > 0.0, 1.0 / ct.maximum(temp, 1e-6), 1.0)
    return temp, top_p, top_k, seed, inv_t


@ct.function
def _chunk(L, i, c, inv_t, V, BV):
    """Scaled logits of chunk c of row i and their token ids, (1, BV) each. NEG past the vocabulary
    and for NaN logits (never picked then; a row of NaN gives token 0)."""
    idx = c * BV + ct.arange(BV, dtype=ct.int32).reshape((1, BV))
    l = ct.load(L, (i, c), shape=(1, BV), padding_mode=ct.PaddingMode.ZERO) * inv_t
    return ct.where(ct.isnan(l), NEG, ct.where(idx < V, l, NEG)), idx


@ct.function
def _threshold(l, e, top_p, k_eff, total, m):
    """Bisection for the top-k / top-p threshold over the values l (e = exp(l - m)): the largest
    threshold in [m - WINDOW, m] that keeps at least k_eff tokens or top_p of the mass."""
    lo = m - WINDOW   # condition holds (kept set big enough)
    hi = m            # tightest possible threshold
    for _ in range(BISECT_STEPS):
        mid = (lo + hi) * 0.5
        keep = l >= mid
        cnt = ct.sum(ct.where(keep, 1.0, 0.0), axis=1)
        mass = ct.sum(ct.where(keep, e, 0.0), axis=1)
        ok = (cnt >= k_eff.astype(ct.float32)) | (mass >= top_p * total)
        lo = ct.where(ok, mid, lo)
        hi = ct.where(ok, hi, mid)
    return lo


@ct.function
def _noisy(l, idx, temp, seed):
    """Gumbel-max scores: l + Gumbel noise when sampling, l when greedy."""
    if temp > 0.0:
        return l - ct.log(-ct.log(_hash_uniform(idx, seed)))
    return l


@ct.function
def _sample_full(L, i, temp, top_p, top_k, seed, inv_t, V, BV):
    """One block over the whole row: threshold by bisection over every token, then Gumbel-max."""
    nchunks = (V + BV - 1) // BV
    thresh = ct.full((1,), NEG, ct.float32)
    if temp > 0.0 and (top_p < 1.0 or top_k > 0):
        m = ct.full((1,), NEG, ct.float32)
        for c in range(nchunks):
            l, _idx = _chunk(L, i, c, inv_t, V, BV)
            m = ct.maximum(m, ct.max(l, axis=1))
        total = ct.zeros((1,), ct.float32)
        for c in range(nchunks):
            l, _idx = _chunk(L, i, c, inv_t, V, BV)
            total = total + ct.sum(ct.exp(l - m), axis=1)
        k_eff = ct.where(top_k > 0, top_k, V + 1)
        lo = m - WINDOW
        hi = m
        for _ in range(BISECT_STEPS):
            mid = (lo + hi) * 0.5
            cnt = ct.zeros((1,), ct.float32)
            mass = ct.zeros((1,), ct.float32)
            for c in range(nchunks):
                l, _idx = _chunk(L, i, c, inv_t, V, BV)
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
        l, idx = _chunk(L, i, c, inv_t, V, BV)
        g = ct.where((idx < V) & (l >= thresh), _noisy(l, idx, temp, seed), NEG)
        cm = ct.max(g, axis=1)
        ca = ct.argmax(g, axis=1).astype(ct.int32) + c * BV
        upd = cm > best
        best = ct.where(upd, cm, best)
        best_idx = ct.where(upd, ca, best_idx)
    return best_idx


@ct.kernel
def _sample_single(L, temps, top_ps, top_ks, seeds, Out, V: int, BV: ct.Constant[int]):
    i = ct.bid(0)
    temp, top_p, top_k, seed, inv_t = _row_params(temps, top_ps, top_ks, seeds, i)
    ct.store(Out, (i,), tile=_sample_full(L, i, temp, top_p, top_k, seed, inv_t, V, BV))


@ct.kernel
def _sample_chunks(L, temps, top_ps, top_ks, seeds, GV, GI, M, S, R, CV, CI, V: int, BV: ct.Constant[int],
                   KC: ct.Constant[int]):
    """Stage 1, block (row i, chunk c): the chunk's best Gumbel-max score and its token (the answer
    without filtering) and, if the row filters, the chunk's max, sum of exp(l - max), its KC largest
    scaled logits (CV, CI: the candidates) and the largest logit left out of them (R)."""
    i = ct.bid(0)
    c = ct.bid(1)
    temp, top_p, top_k, seed, inv_t = _row_params(temps, top_ps, top_ks, seeds, i)
    l, idx = _chunk(L, i, c, inv_t, V, BV)
    g = ct.where(idx < V, _noisy(l, idx, temp, seed), NEG)
    ct.store(GV, (i, c), tile=ct.max(g, axis=1).reshape((1, 1)))
    ct.store(GI, (i, c), tile=(ct.argmax(g, axis=1).astype(ct.int32) + c * BV).reshape((1, 1)))
    if temp > 0.0 and (top_p < 1.0 or top_k > 0):
        m = ct.max(l, axis=1, keepdims=True)
        ct.store(M, (i, c), tile=m)
        ct.store(S, (i, c), tile=ct.sum(ct.where(idx < V, ct.exp(l - m), 0.0), axis=1, keepdims=True))
        ar = ct.arange(BV, dtype=ct.int32).reshape((1, BV))
        kr = ct.arange(KC, dtype=ct.int32).reshape((1, KC))
        cv = ct.full((1, KC), NEG, ct.float32)
        ci = ct.zeros((1, KC), ct.int32)
        for k in range(KC):
            a = ct.argmax(l, axis=1).astype(ct.int32).reshape((1, 1))
            cv = ct.where(kr == k, ct.max(l, axis=1, keepdims=True), cv)
            ci = ct.where(kr == k, a + c * BV, ci)
            l = ct.where(ar == a, NEG, l)
        ct.store(CV, (i, c), tile=cv)
        ct.store(CI, (i, c), tile=ci)
        ct.store(R, (i, c), tile=ct.max(l, axis=1, keepdims=True))


@ct.kernel
def _sample_finish(L, temps, top_ps, top_ks, seeds, GV, GI, M, S, R, CV, CI, Out, V: int,
                   BV: ct.Constant[int], NC: ct.Constant[int], KC: ct.Constant[int]):
    """Stage 2, one block per row. No filtering: the best chunk's token. Filtering: the threshold by
    bisection over the candidates, then Gumbel-max over them. Every token at or above that threshold
    is a candidate when it is above every left-out logit (R); then each bisection step decides as it
    would over the whole row, and so does the pick. Otherwise (top-p alone over a flat distribution)
    the row is done again by one block over every token (_sample_full)."""
    i = ct.bid(0)
    temp, top_p, top_k, seed, inv_t = _row_params(temps, top_ps, top_ks, seeds, i)
    if temp > 0.0 and (top_p < 1.0 or top_k > 0):
        mc = ct.load(M, (i, 0), shape=(1, NC))
        m = ct.max(mc, axis=1)
        total = ct.sum(ct.load(S, (i, 0), shape=(1, NC)) * ct.exp(mc - m.reshape((1, 1))), axis=1)
        cv = ct.load(CV, (i, 0), shape=(1, NC * KC))
        k_eff = ct.where(top_k > 0, top_k, V + 1)
        lo = _threshold(cv, ct.exp(cv - m.reshape((1, 1))), top_p, k_eff, total, m)
        if (lo > ct.max(ct.load(R, (i, 0), shape=(1, NC)), axis=1)).reshape(()):
            ci = ct.load(CI, (i, 0), shape=(1, NC * KC))
            g = ct.where(cv >= lo.reshape((1, 1)), _noisy(cv, ci, temp, seed), NEG)
            a = ct.argmax(g, axis=1).astype(ct.int32).reshape((1, 1))
            pos = ct.arange(NC * KC, dtype=ct.int32).reshape((1, NC * KC))
            ct.store(Out, (i,), tile=ct.sum(ct.where(pos == a, ci, 0), axis=1))
        else:
            ct.store(Out, (i,), tile=_sample_full(L, i, temp, top_p, top_k, seed, inv_t, V, BV))
    else:
        gv = ct.load(GV, (i, 0), shape=(1, NC))
        a = ct.argmax(gv, axis=1).astype(ct.int32).reshape((1, 1))   # first chunk on ties: lowest token
        pos = ct.arange(NC, dtype=ct.int32).reshape((1, NC))
        ct.store(Out, (i,), tile=ct.sum(ct.where(pos == a, ct.load(GI, (i, 0), shape=(1, NC)), 0), axis=1))


# stage-1 chunk width and candidates kept per chunk. With top_k <= SAMPLE_KC the candidates always
# hold the kept tokens, however they cluster (frequent tokens have low ids: one chunk may hold all);
# top-p alone falls back only when one chunk holds more kept tokens than that. 248K vocabulary,
# top-k 20 (RTX 5060 Ti): 0.04 / 0.08 / 0.36 ms for 1 / 3 / 16 rows vs 1.73 ms for one block per row;
# BV 4096 was 20-30% slower, KC 16 ~35% faster at 3+ rows but falls back on clustered top-k 20.
SAMPLE_BV, SAMPLE_KC = 8192, 32


def sample(logits, temperatures, top_ps, top_ks, seeds, out, n_rows=None):
    """logits [B, V] f32; temperatures/top_ps [B] f32; top_ks/seeds [B] i32 -> out [B] i32.
    temperature <= 0: greedy. top_p >= 1 and top_k <= 0 disable filtering.

    Two stages: blocks over (row, vocabulary chunk) reduce the row to a few numbers and candidates,
    then one block per row finishes from those (see _sample_finish). Same tokens as one block per
    row (sample_single), up to the order of float sums in the top-p mass."""
    B, V = logits.shape
    n = n_rows or B
    BV, KC = SAMPLE_BV, SAMPLE_KC
    NC = 1 << (ct.cdiv(V, BV) - 1).bit_length()   # chunks, a power of two (those past V are empty)
    f = lambda w, dt: DeviceTensor.empty((B, w), dt)
    GV, GI, M, S, R = f(NC, "f32"), f(NC, "i32"), f(NC, "f32"), f(NC, "f32"), f(NC, "f32")
    CV, CI = f(NC * KC, "f32"), f(NC * KC, "i32")
    launch(_sample_chunks, (n, NC), logits, temperatures, top_ps, top_ks, seeds, GV, GI, M, S, R, CV, CI, V, BV, KC)
    launch(_sample_finish, n, logits, temperatures, top_ps, top_ks, seeds, GV, GI, M, S, R, CV, CI, out, V, BV,
           NC, KC)
    return out


def sample_single(logits, temperatures, top_ps, top_ks, seeds, out, n_rows=None):
    """sample with one block per row over the whole vocabulary (the reference for the two stages)."""
    B, V = logits.shape
    launch(_sample_single, n_rows or B, logits, temperatures, top_ps, top_ks, seeds, out, V, 4096)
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
