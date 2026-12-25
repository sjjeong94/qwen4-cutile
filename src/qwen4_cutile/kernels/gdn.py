"""Gated DeltaNet (linear attention) kernels.

Layouts (per GDN layer)
  proj      [T, conv_dim + Hv*Dv + 2*Hv]  fused in-projection: qkv | z | b | a
  conv out  [T, conv_dim] viewed as [T, 2*Hk + Hv, Dk] (q heads, k heads, v heads; Dk == Dv)
  conv_state [slots, K-1, conv_dim]  last K-1 conv inputs, oldest first
  ssm_state  [slots, Hv, Dk, Dv] float32 or bfloat16 (computed in float32, rounded when stored)
  tok_info  int32 [T, 2]  = (index of token within this step's chunk, slot)
  seq_info  int32 [B, 3]  = (slot, first token row, number of tokens); the chunked (prefill) kernels
            take a 4th column, the sequence's first chunk in the chunk table (see chunk_table)

Speculative decoding verifies n = 1 + drafts tokens per sequence and may reject any suffix. The
decode kernels then take a 4th seq_info column, the first of n - 1 backup rows (-1 for none). With
BAK=True the conv kernel also writes the state after token j + 1 to backup row (first + j), j = 0 .. n - 2,
so a sequence that keeps only its first m < n tokens is rolled back by copying row (first + m - 1)
into the slot. The recurrent state is 1 MB per layer, too much to store after every token: its kernel saves
the state before the first token (row: the 5th column; the engine passes a free slot of the states themselves)
and tokens' inputs (rows first + j), and delta_rule_replay runs the same arithmetic again over the tokens that stay.

Prefix caching snapshots a prefill sequence's state at a block boundary inside its chunk, so the
prefill need not stop there. seq_info then has two more columns, (snapshot row, token offset), and
the conv update (SNAP=True) writes the conv state after `offset` tokens to that snapshot row. The
chunked kernels take the same pair through chunk_table, which starts a chunk at the offset; the
scan writes the state there and, for a bf16 state, continues from its rounded value, so the result
is the same as stopping the prefill at the offset (which a request reusing the snapshot does).
"""

import cuda.tile as ct

from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO
NO_BACKUP, SAVE, REPLAY = 0, 1, 2     # _delta_rule_recurrent's BAK
CHUNK = 64   # chunked delta rule: tokens per chunk
CHUNK_OUT_BF16 = True    # chunked output pass in bf16 (the state chain stays tf32)


@ct.kernel
def _causal_conv1d(X, CS, WT, TI, Y, K: ct.Constant[int], BC: ct.Constant[int]):
    t = ct.bid(0)
    c = ct.bid(1)
    li = ct.load(TI, (t, 0), shape=())
    slot = ct.load(TI, (t, 1), shape=())
    acc = ct.zeros((1, BC), ct.float32)
    for j in range(K):
        r = li - (K - 1) + j
        if r >= 0:
            xj = ct.load(X, (t - (K - 1) + j, c), shape=(1, BC))
        else:
            xj = ct.load(CS, (slot, r + (K - 1), c), shape=(1, 1, BC)).reshape((1, BC))
        wj = ct.load(WT, (j, c), shape=(1, BC))
        acc = acc + xj.astype(ct.float32) * wj.astype(ct.float32)
    y = acc / (1.0 + ct.exp(-acc))
    ct.store(Y, (t, c), tile=y.astype(Y.dtype))


@ct.kernel
def _conv_state_update(X, CS, SI, Bak, Snap, K: ct.Constant[int], BC: ct.Constant[int], BAK: ct.Constant[bool],
                       SNAP: ct.Constant[bool]):
    i = ct.bid(0)
    c = ct.bid(1)
    slot = ct.load(SI, (i, 0), shape=())
    start = ct.load(SI, (i, 1), shape=())
    n = ct.load(SI, (i, 2), shape=())
    if SNAP:  # state after `off` tokens -> snapshot row sn, also before the in-place update
        sn = ct.load(SI, (i, 4), shape=())
        off = ct.load(SI, (i, 5), shape=())
        if sn >= 0:
            for k in range(K - 1):
                src = off + k
                if src >= K - 1:
                    r = ct.load(X, (start + src - (K - 1), c), shape=(1, BC))
                else:
                    r = ct.load(CS, (slot, src, c), shape=(1, 1, BC)).reshape((1, BC))
                ct.store(Snap, (sn, k, c), tile=r.reshape((1, 1, BC)))
    if BAK:  # state after j + 1 tokens -> row bk + j, written before the in-place update below
        bk = ct.load(SI, (i, 3), shape=())
        if bk >= 0:
            for j in range(n - 1):
                for k in range(K - 1):
                    src = j + 1 + k
                    if src >= K - 1:
                        r = ct.load(X, (start + src - (K - 1), c), shape=(1, BC))
                    else:
                        r = ct.load(CS, (slot, src, c), shape=(1, 1, BC)).reshape((1, BC))
                    ct.store(Bak, (bk + j, k, c), tile=r.reshape((1, 1, BC)))
    # new_state[k] = concat(old_state, x)[n + k]. Writing k in ascending order is safe in
    # place: row k reads old index n + k > k (n >= 1), which has not been overwritten yet.
    for k in range(K - 1):
        src = n + k
        if src >= K - 1:
            r = ct.load(X, (start + src - (K - 1), c), shape=(1, BC))
        else:
            r = ct.load(CS, (slot, src, c), shape=(1, 1, BC)).reshape((1, BC))
        ct.store(CS, (slot, k, c), tile=r.reshape((1, 1, BC)))


def causal_conv1d(x, conv_state, weight_t, tok_info, seq_info, out, n_tokens=None, n_seqs=None, backup=None,
                  snapshot=None):
    """x: [T, C] (may be strided), weight_t: [K, C], out: [T, C]. Updates conv_state.

    backup: [rows, K-1, C]; requires a 4-column seq_info. snapshot: [rows, K-1, C]; requires a
    6-column seq_info (see module docstring)."""
    T, C = x.shape
    K = weight_t.shape[0]
    BC = 1024
    launch(_causal_conv1d, (n_tokens or T, ct.cdiv(C, BC)), x, conv_state, weight_t, tok_info, out, K, BC)
    launch(_conv_state_update, (n_seqs or seq_info.shape[0], ct.cdiv(C, BC)), x, conv_state, seq_info,
           conv_state if backup is None else backup, conv_state if snapshot is None else snapshot, K, BC,
           backup is not None, snapshot is not None)
    return out


@ct.kernel
def _delta_rule_recurrent(QKV, BA, A_log, dt_bias, State, SI, O, Bak, BakQKV, BakBA, Z, NW, eps: float, scale: float,
                          Hk: ct.Constant[int], Hv: ct.Constant[int],
                          Dk: ct.Constant[int], BV: ct.Constant[int], BAK: ct.Constant[int],
                          NORM: ct.Constant[bool]):
    """BAK: SAVE the state and the inputs, or REPLAY them (no output). NORM: the output goes through
    norm._rmsnorm_gated (sigmoid gate Z, weight NW)."""
    i = ct.bid(0)
    h = ct.bid(1)
    vc = ct.bid(2)
    slot = ct.load(SI, (i, 0), shape=())
    start = ct.load(SI, (i, 1), shape=())
    n = ct.load(SI, (i, 2), shape=())
    kh = h // (Hv // Hk)
    bk = -1
    if BAK == SAVE:
        bk = ct.load(SI, (i, 3), shape=())
    if BAK == REPLAY:
        S0 = ct.load(Bak, (ct.load(SI, (i, 4), shape=()), h, 0, vc), shape=(1, 1, Dk, BV))
    else:
        S0 = ct.load(State, (slot, h, 0, vc), shape=(1, 1, Dk, BV))
    if BAK == SAVE:
        if bk >= 0:
            ct.store(Bak, (ct.load(SI, (i, 4), shape=()), h, 0, vc), tile=S0)
    S = S0.reshape((Dk, BV)).astype(ct.float32)
    neg_a = -ct.exp(ct.load(A_log, (h,), shape=()).astype(ct.float32))
    dtb = ct.load(dt_bias, (h,), shape=()).astype(ct.float32)
    for s in range(n):
        t = start + s
        q0 = ct.load(QKV, (t, kh, 0), shape=(1, 1, Dk))
        k0 = ct.load(QKV, (t, Hk + kh, 0), shape=(1, 1, Dk))
        v0 = ct.load(QKV, (t, 2 * Hk + h, vc), shape=(1, 1, BV))
        b0 = ct.load(BA, (t, h), shape=())
        a0 = ct.load(BA, (t, Hv + h), shape=())
        if BAK == SAVE:
            if bk >= 0:
                if s < n - 1:      # (heads that share q and k store the same values)
                    ct.store(BakQKV, (bk + s, kh, 0), tile=q0)
                    ct.store(BakQKV, (bk + s, Hk + kh, 0), tile=k0)
                    ct.store(BakQKV, (bk + s, 2 * Hk + h, vc), tile=v0)
                    ct.store(BakBA, (bk + s, h), tile=b0)
                    ct.store(BakBA, (bk + s, Hv + h), tile=a0)
        q = q0.reshape((Dk, 1)).astype(ct.float32)
        k = k0.reshape((Dk, 1)).astype(ct.float32)
        v = v0.reshape((1, BV)).astype(ct.float32)
        q = q * ct.rsqrt(ct.sum(q * q) + 1e-6) * scale
        k = k * ct.rsqrt(ct.sum(k * k) + 1e-6)
        b = b0.astype(ct.float32)
        a = a0.astype(ct.float32)
        beta = 1.0 / (1.0 + ct.exp(-b))
        x = a + dtb
        sp = ct.where(x > 20.0, x, ct.log(1.0 + ct.exp(ct.minimum(x, 20.0))))
        S = S * ct.exp(neg_a * sp)
        kv = ct.sum(S * k, axis=0, keepdims=True)
        S = S + k * ((v - kv) * beta)
        if BAK != REPLAY:
            o = ct.sum(S * q, axis=0, keepdims=True)
            if NORM:
                o = o.astype(ct.bfloat16).astype(ct.float32)
                inv = ct.rsqrt(ct.sum(o * o, axis=1, keepdims=True) / BV + eps)
                o = ct.load(NW, (0,), shape=(BV,)).astype(ct.float32).reshape((1, BV)) \
                    * (o * inv).astype(ct.bfloat16).astype(ct.float32)
                z = ct.load(Z, (t, h, 0), shape=(1, 1, BV)).reshape((1, BV)).astype(ct.float32)
                o = o / (1.0 + ct.exp(-z))
            ct.store(O, (t, h, vc), tile=o.reshape((1, 1, BV)).astype(O.dtype))
        if State.dtype != ct.float32:
            # round between tokens as if each were its own step (state stored, then reloaded), so a
            # speculative verify gives exactly the logits of plain one-token decode steps
            S = S.astype(State.dtype).astype(ct.float32)
    ct.store(State, (slot, h, 0, vc), tile=S.reshape((1, 1, Dk, BV)).astype(State.dtype))


def delta_rule_recurrent(qkv3, ba, A_log, dt_bias, ssm_state, seq_info, out, Hk, Hv, Dk, BV=128, n_seqs=None,
                         backup=None, norm=None):
    """qkv3: conv output [T, 2Hk+Hv, Dk]; ba: [T, 2Hv] (b | a); out: [T, Hv, Dv].

    backup: (states [sequences, Hv, Dk, Dv] of the state dtype, qkv3 rows [rows, 2Hk+Hv, Dk], ba rows
    [rows, 2Hv]); requires a 5-column seq_info (see module docstring).

    norm: (z, w, eps) to apply norm.rmsnorm_gated to the output (BV = Dv).

    BV = 128 (one block per sequence and head) was fastest at every batch size from 1 to 32: with a
    bf16 state, batch 16 takes 1.8 ms over 24 layers against 3.5 ms with BV = 32."""
    B = n_seqs or seq_info.shape[0]
    Dv = out.shape[2]
    assert norm is None or BV == Dv
    launch(_delta_rule_recurrent, (B, Hv, Dv // BV), qkv3, ba, A_log, dt_bias, ssm_state,
           seq_info, out, *((ssm_state, qkv3, ba) if backup is None else backup), *(norm or (out, A_log, 0.0)),
           Dk ** -0.5, Hk, Hv, Dk, BV, NO_BACKUP if backup is None else SAVE, norm is not None)
    return out


def delta_rule_replay(A_log, dt_bias, ssm_state, seq_info, backup, Hk, Hv, Dk, n_seqs, BV=128):
    """Roll sequences back after a step with this backup: the slot's state (or that of any other slot) becomes what it was
    after the step's first m tokens, bit for bit. seq_info rows: (slot, first backup row, m, -1, backup state row)."""
    launch(_delta_rule_recurrent, (n_seqs, Hv, Dk // BV), backup[1], backup[2], A_log, dt_bias, ssm_state, seq_info,
           backup[1], *backup, backup[1], A_log, 0.0, Dk ** -0.5, Hk, Hv, Dk, BV, REPLAY, False)


@ct.function
def _mm(x, y, acc):
    """f32 matmul on tensor cores (tf32 inputs, f32 accumulate)."""
    return ct.mma(x.astype(ct.tfloat32), y.astype(ct.tfloat32), acc)


@ct.function
def _mmb(x, y, acc):
    """bf16 matmul (f32 accumulate): for products that only feed the output, not the state."""
    return ct.mma(x.astype(ct.bfloat16), y.astype(ct.bfloat16), acc)


@ct.function
def _mm3(x, y, acc):
    """f32-accurate matmul from three tf32 products (hi*hi + hi*lo + lo*hi)."""
    xh = x.astype(ct.tfloat32)
    yh = y.astype(ct.tfloat32)
    xl = (x - xh.astype(ct.float32)).astype(ct.tfloat32)
    yl = (y - yh.astype(ct.float32)).astype(ct.tfloat32)
    acc = ct.mma(xl, yh, acc)
    acc = ct.mma(xh, yl, acc)
    return ct.mma(xh, yh, acc)


@ct.function
def _tril_inv16(A3):
    """(I - A)^-1 for a batch of strictly lower triangular 16x16 blocks [N, 16, 16]."""
    r = ct.arange(16, dtype=ct.int32)
    ri = r.reshape((1, 16, 1))
    rj = r.reshape((1, 1, 16))
    Tm = ct.where(ri == rj, 1.0, 0.0) + ct.zeros(A3.shape, ct.float32)
    for row in range(1, 16):
        sel = ri == row
        a_row = ct.sum(ct.where(sel, A3, 0.0), axis=1, keepdims=True)                    # (N, 1, 16)
        upd = ct.sum(ct.permute(a_row, (0, 2, 1)) * Tm, axis=1, keepdims=True)           # A[row, :] @ Tm
        Tm = ct.where(sel, Tm + upd, Tm)
    return Tm


@ct.function
def _merge(X0, X1, A10):
    """[[X0, 0], [X1 A10 X0, X1]]: inverse of a 2x2 block lower triangular (I - A)."""
    n = X0.shape[0]
    low = _mm3(_mm3(X1, A10, ct.zeros((n, n), ct.float32)), X0, ct.zeros((n, n), ct.float32))
    top = ct.cat((X0, ct.zeros((n, n), ct.float32)), axis=1)
    return ct.cat((top, ct.cat((low, X1), axis=1)), axis=0)


@ct.function
def _tril_inv64(A):
    """(I - A)^-1 for a strictly lower triangular 64x64 A: 16x16 diagonal blocks by forward
    substitution (15 dependent steps instead of 63, the chain was 80% of the pass), then two levels
    of block merges with f32-accurate (3xTF32) matmuls.

    The forward substitution itself is kept for the diagonal blocks: the power-product form
    prod(I + A^(2^k)) is unstable here, since real keys are strongly correlated, A^k blows up and the
    cancellation loses all precision."""
    d = ct.cat((ct.cat((ct.extract(A, (0, 0), shape=(16, 16)).reshape((1, 16, 16)),
                        ct.extract(A, (1, 1), shape=(16, 16)).reshape((1, 16, 16))), axis=0),
                ct.cat((ct.extract(A, (2, 2), shape=(16, 16)).reshape((1, 16, 16)),
                        ct.extract(A, (3, 3), shape=(16, 16)).reshape((1, 16, 16))), axis=0)), axis=0)
    T = _tril_inv16(d)
    t0 = ct.extract(T, (0, 0, 0), shape=(1, 16, 16)).reshape((16, 16))
    t1 = ct.extract(T, (1, 0, 0), shape=(1, 16, 16)).reshape((16, 16))
    t2 = ct.extract(T, (2, 0, 0), shape=(1, 16, 16)).reshape((16, 16))
    t3 = ct.extract(T, (3, 0, 0), shape=(1, 16, 16)).reshape((16, 16))
    x01 = _merge(t0, t1, ct.extract(A, (1, 0), shape=(16, 16)))
    x23 = _merge(t2, t3, ct.extract(A, (3, 2), shape=(16, 16)))
    return _merge(x01, x23, ct.extract(A, (1, 0), shape=(32, 32)))


@ct.function
def _chunk_inputs(QKV, BA, A_log, dt_bias, t0, m, h, kh, scale, Hk: ct.Constant[int], Hv: ct.Constant[int],
                  Dk: ct.Constant[int], C: ct.Constant[int]):
    """Normalized q, k [C, Dk], beta and cumulative log-decay G [C, 1] of one chunk; padded rows have
    beta = 0 and no decay."""
    ri = ct.arange(C, dtype=ct.int32).reshape((C, 1))
    valid = ri < m
    Qs = QKV.slice(0, t0, t0 + m)
    Bs = BA.slice(0, t0, t0 + m)
    q = ct.load(Qs, (0, kh, 0), shape=(C, 1, Dk), padding_mode=ZERO).reshape((C, Dk)).astype(ct.float32)
    k = ct.load(Qs, (0, Hk + kh, 0), shape=(C, 1, Dk), padding_mode=ZERO).reshape((C, Dk)).astype(ct.float32)
    b = ct.load(Bs, (0, h), shape=(C, 1), padding_mode=ZERO).astype(ct.float32)
    a = ct.load(Bs, (0, Hv + h), shape=(C, 1), padding_mode=ZERO).astype(ct.float32)
    neg_a = -ct.exp(ct.load(A_log, (h,), shape=()).astype(ct.float32))
    dtb = ct.load(dt_bias, (h,), shape=()).astype(ct.float32)
    q = q * ct.rsqrt(ct.sum(q * q, axis=1, keepdims=True) + 1e-6) * scale
    k = k * ct.rsqrt(ct.sum(k * k, axis=1, keepdims=True) + 1e-6)
    beta = ct.where(valid, 1.0 / (1.0 + ct.exp(-b)), 0.0)
    x = a + dtb
    sp = ct.where(x > 20.0, x, ct.log(1.0 + ct.exp(ct.minimum(x, 20.0))))
    g = ct.where(valid, neg_a * sp, 0.0)
    return q, k, beta, ct.cumsum(g, axis=0)


@ct.kernel(occupancy=2)
def _delta_rule_chunk_prep(QKV, BA, A_log, dt_bias, CT, Wk, U0, Am, Gs, scale: float,
                           Hk: ct.Constant[int], Hv: ct.Constant[int], Dk: ct.Constant[int],
                           Dv: ct.Constant[int], C: ct.Constant[int], LP: ct.Constant[bool]):
    """Chunked gated delta rule, pass 1: everything that does not depend on the state, one block per
    (chunk, head). With decay[i,j] = exp(G_i - G_j), G = cumsum(g):

        A    = -tril_strict((beta*k) k^T * decay)
        Tm   = (I - A)^-1                       blockwise, see _tril_inv64
        W    = Tm (beta*k*exp(G))               U0 = Tm (beta*v)
        Am   = tril(q k^T * decay)
    """
    ci = ct.bid(0)
    h = ct.bid(1)
    t0 = ct.load(CT, (ci, 0), shape=())
    m = ct.load(CT, (ci, 1), shape=())
    kh = h // (Hv // Hk)
    q, k, beta, G = _chunk_inputs(QKV, BA, A_log, dt_bias, t0, m, h, kh, scale, Hk, Hv, Dk, C)
    v = ct.load(QKV.slice(0, t0, t0 + m), (0, 2 * Hk + h, 0), shape=(C, 1, Dv),
                padding_mode=ZERO).reshape((C, Dv)).astype(ct.float32)

    r = ct.arange(C, dtype=ct.int32)
    ri = r.reshape((C, 1))
    rj = r.reshape((1, C))
    lower_incl = rj <= ri
    decay = ct.exp(ct.where(lower_incl, G - G.reshape((1, C)), -1.0e30))  # (C, C), 0 above the diagonal

    kb = k * beta
    kkT = _mm(kb, ct.transpose(k), ct.zeros((C, C), ct.float32))
    A = ct.where(rj < ri, -(kkT * decay), 0.0)
    Tm = _tril_inv64(A)

    U = _mm(Tm, v * beta, ct.zeros((C, Dv), ct.float32))
    W = _mm(Tm, kb * ct.exp(G), ct.zeros((C, Dk), ct.float32))
    if LP:
        qkT = _mmb(q, ct.transpose(k), ct.zeros((C, C), ct.float32))
    else:
        qkT = _mm(q, ct.transpose(k), ct.zeros((C, C), ct.float32))
    ct.store(U0, (ci, h, 0, 0), tile=U.reshape((1, 1, C, Dv)))
    ct.store(Wk, (ci, h, 0, 0), tile=W.reshape((1, 1, C, Dk)))
    ct.store(Am, (ci, h, 0, 0), tile=ct.where(lower_incl, qkT * decay, 0.0).reshape((1, 1, C, C)).astype(Am.dtype))
    ct.store(Gs, (ci, h, 0), tile=G.reshape((1, 1, C)))


@ct.kernel(occupancy=2)      # (38 -> 34 ms per 4,096-token chunk)
def _delta_rule_chunk_state(QKV, State, SI, CT, Wk, U0, Gs, Hs, Snap,
                            Hk: ct.Constant[int], Hv: ct.Constant[int], Dk: ct.Constant[int],
                            BV: ct.Constant[int], C: ct.Constant[int], SNAP: ct.Constant[bool]):
    """Pass 2, serial over the chunks of one sequence: only the state chain, matmuls only.

        Hs[c] = S                               (state at the chunk's start, for pass 3)
        U     = U0 - W S                        (stored over U0)
        S'    = exp(G_last) S + (k*exp(G_last - G))^T U

    With SNAP, the state after the sequence's first `snapc` chunks goes to snapshot row sn (if
    sn >= 0) and, for a low-precision state, continues rounded (see the module docstring).
    """
    i = ct.bid(0)
    h = ct.bid(1)
    vc = ct.bid(2)
    slot = ct.load(SI, (i, 0), shape=())
    chunk0 = ct.load(SI, (i, 3), shape=())
    nch = ct.load(SI, (i, 4), shape=())
    kh = h // (Hv // Hk)
    ri = ct.arange(C, dtype=ct.int32).reshape((C, 1))

    S = ct.load(State, (slot, h, 0, vc), shape=(1, 1, Dk, BV)).reshape((Dk, BV)).astype(ct.float32)
    for c in range(nch):
        ci = chunk0 + c
        t0 = ct.load(CT, (ci, 0), shape=())
        m = ct.load(CT, (ci, 1), shape=())
        ct.store(Hs, (ci, h, 0, vc), tile=S.reshape((1, 1, Dk, BV)).astype(Hs.dtype))
        k = ct.load(QKV.slice(0, t0, t0 + m), (0, Hk + kh, 0), shape=(C, 1, Dk),
                    padding_mode=ZERO).reshape((C, Dk)).astype(ct.float32)
        k = k * ct.rsqrt(ct.sum(k * k, axis=1, keepdims=True) + 1e-6)
        G = ct.load(Gs, (ci, h, 0), shape=(1, 1, C)).reshape((C, 1))
        G_last = ct.max(ct.where(ri == m - 1, G, -1.0e30))
        W = ct.load(Wk, (ci, h, 0, 0), shape=(1, 1, C, Dk)).reshape((C, Dk))
        U = ct.load(U0, (ci, h, 0, vc), shape=(1, 1, C, BV)).reshape((C, BV))
        U = U - _mm(W, S, ct.zeros((C, BV), ct.float32))
        ct.store(U0, (ci, h, 0, vc), tile=U.reshape((1, 1, C, BV)))
        kd = k * ct.where(ri < m, ct.exp(G_last - G), 0.0)
        S = _mm(ct.transpose(kd), U, S * ct.exp(G_last))
        if SNAP:
            if c + 1 == ct.load(SI, (i, 6), shape=()):
                if State.dtype != ct.float32:
                    S = S.astype(State.dtype).astype(ct.float32)
                sn = ct.load(SI, (i, 5), shape=())
                if sn >= 0:
                    ct.store(Snap, (sn, h, 0, vc), tile=S.reshape((1, 1, Dk, BV)).astype(Snap.dtype))
    ct.store(State, (slot, h, 0, vc), tile=S.reshape((1, 1, Dk, BV)).astype(State.dtype))


@ct.kernel(occupancy=2)
def _delta_rule_chunk_out(QKV, CT, U, Am, Gs, Hs, O, scale: float, Hk: ct.Constant[int], Hv: ct.Constant[int],
                          Dk: ct.Constant[int], C: ct.Constant[int], LP: ct.Constant[bool]):
    """Pass 3, one block per (chunk, head), all in parallel: out = (q*exp(G)) Hs[c] + Am U."""
    ci = ct.bid(0)
    h = ct.bid(1)
    t0 = ct.load(CT, (ci, 0), shape=())
    m = ct.load(CT, (ci, 1), shape=())
    kh = h // (Hv // Hk)
    Dv = Dk
    q = ct.load(QKV.slice(0, t0, t0 + m), (0, kh, 0), shape=(C, 1, Dk),
                padding_mode=ZERO).reshape((C, Dk)).astype(ct.float32)
    q = q * ct.rsqrt(ct.sum(q * q, axis=1, keepdims=True) + 1e-6) * scale
    G = ct.load(Gs, (ci, h, 0), shape=(1, 1, C)).reshape((C, 1))
    S = ct.load(Hs, (ci, h, 0, 0), shape=(1, 1, Dk, Dv)).reshape((Dk, Dv))
    A = ct.load(Am, (ci, h, 0, 0), shape=(1, 1, C, C)).reshape((C, C))
    Un = ct.load(U, (ci, h, 0, 0), shape=(1, 1, C, Dv)).reshape((C, Dv))
    if LP:
        out = _mmb(q * ct.exp(G), S, ct.zeros((C, Dv), ct.float32))
        out = _mmb(A, Un, out)
    else:
        out = _mm(q * ct.exp(G), S.astype(ct.float32), ct.zeros((C, Dv), ct.float32))
        out = _mm(A.astype(ct.float32), Un, out)
    ct.store(O.slice(0, t0, t0 + m), (0, h, 0), tile=out.reshape((C, 1, Dv)).astype(O.dtype))


def chunk_table(seqs, C=None):
    """seqs: [(slot, first token row, n[, snapshot row, snapshot offset])] -> (seq_info rows
    (slot, first token row, n, first chunk, chunks, snapshot row, chunks before the snapshot), and
    the chunk table [(first token row, tokens)]).

    A snapshot offset (0 < offset <= n; row -1 means round there without saving) starts a new chunk,
    so the state there is a chunk boundary; -1 in the last column means no snapshot."""
    C = C or CHUNK
    info, chunks = [], []
    for slot, start, n, *snap in seqs:
        sn, off = snap if snap else (-1, None)
        c0, sc = len(chunks), -1
        for a, b in ((0, n),) if off is None else ((0, off), (off, n)):
            chunks += [(start + o, min(C, b - o)) for o in range(a, b, C)]
            if b == off:
                sc = len(chunks) - c0
        info.append((slot, start, n, c0, len(chunks) - c0, sn, sc))
    return info, chunks


def delta_rule_chunked(qkv3, ba, A_log, dt_bias, ssm_state, seq_info, out, Hk, Hv, Dk, chunks, BV=64, C=None,
                       n_seqs=None, n_chunks=None, snapshot=None, snap_round=False):
    """Same contract as delta_rule_recurrent, for multi-token (prefill) sequences.

    seq_info: int32 [B, 7] and chunks: int32 [NC, 2] = (first token row, tokens), both from
    chunk_table. snapshot: [rows, Hv, Dk, Dv] for the snapshot rows; snap_round: some sequence has
    a snapshot offset (with or without a row). out: None to allocate it [T, Hv, Dk] here, once some of the
    workspace is free again (the lowest memory peak)."""
    C = C or CHUNK
    assert C == 64, "the blockwise inverse (_tril_inv64) is written for 64-token chunks"
    B = n_seqs or seq_info.shape[0]
    NC = n_chunks or chunks.shape[0]
    NCp = chunks.shape[0]
    Dv = Dk
    assert out is None or out.shape[2] == Dv
    mid = "bf16" if CHUNK_OUT_BF16 else "f32"
    Wk = DeviceTensor.empty((NCp, Hv, C, Dk), "f32")
    U0 = DeviceTensor.empty((NCp, Hv, C, Dv), "f32")
    Am = DeviceTensor.empty((NCp, Hv, C, C), mid)
    Gs = DeviceTensor.empty((NCp, Hv, C), "f32")
    Hs = DeviceTensor.empty((NCp, Hv, Dk, Dv), mid)
    scale = Dk ** -0.5
    launch(_delta_rule_chunk_prep, (NC, Hv), qkv3, ba, A_log, dt_bias, chunks, Wk, U0, Am, Gs, scale,
           Hk, Hv, Dk, Dv, C, CHUNK_OUT_BF16)
    launch(_delta_rule_chunk_state, (B, Hv, Dv // BV), qkv3, ssm_state, seq_info, chunks, Wk, U0, Gs, Hs,
           ssm_state if snapshot is None else snapshot, Hk, Hv, Dk, BV, C, snapshot is not None or snap_round)
    del Wk
    if out is None:
        out = DeviceTensor.empty((qkv3.shape[0], Hv, Dv), "bf16")
    launch(_delta_rule_chunk_out, (NC, Hv), qkv3, chunks, U0, Am, Gs, Hs, out, scale, Hk, Hv, Dk, C,
           CHUNK_OUT_BF16)
    return out
