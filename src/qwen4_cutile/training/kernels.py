"""Kernels for training the DFlash2 draft model: backward passes, losses and the optimizer.

Serving's kernels compute the forward pass where they can (norm, convolution), so that both agree. All tensors are f32:
weights, activations and gradients. Matrix products round their inputs to bf16, as serving does, and add up in f32.

Rows [N] are blocks of BLOCK tokens, one after the other; context rows [T] are those of the samples of a batch. SPAN [A, 2]
i32 has for each block its context: first row and end.
"""

import cuda.tile as ct

from qwen4_cutile.kernels.dflash2 import NEG, _attend, _norm_rope
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

ZERO = ct.PaddingMode.ZERO
BLOCK = 8
B = 64              # rows, columns and inner size of a tile of a matrix product


# ---- matrix products
@ct.kernel
def _mul_nt(X, W, Y):
    acc = ct.zeros((B, B), ct.float32)
    for k in range(ct.num_tiles(X, 1, shape=(B, B))):
        x = ct.load(X, (ct.bid(1), k), shape=(B, B), padding_mode=ZERO).astype(ct.bfloat16)
        w = ct.load(W, (k, ct.bid(0)), shape=(B, B), order=(1, 0), padding_mode=ZERO).astype(ct.bfloat16)
        acc = ct.mma(x, w, acc)
    ct.store(Y, (ct.bid(1), ct.bid(0)), tile=acc)


@ct.kernel
def _mul_nn(Y, W, X):
    acc = ct.zeros((B, B), ct.float32)
    for n in range(ct.num_tiles(Y, 1, shape=(B, B))):
        y = ct.load(Y, (ct.bid(1), n), shape=(B, B), padding_mode=ZERO).astype(ct.bfloat16)
        w = ct.load(W, (n, ct.bid(0)), shape=(B, B), padding_mode=ZERO).astype(ct.bfloat16)
        acc = ct.mma(y, w, acc)
    ct.store(X, (ct.bid(1), ct.bid(0)), tile=acc)


@ct.kernel
def _mul_tn(Y, X, G):
    acc = ct.load(G, (ct.bid(1), ct.bid(0)), shape=(B, B), padding_mode=ZERO)
    for m in range(ct.num_tiles(X, 0, shape=(B, B))):
        y = ct.load(Y, (ct.bid(1), m), shape=(B, B), order=(1, 0), padding_mode=ZERO).astype(ct.bfloat16)
        x = ct.load(X, (m, ct.bid(0)), shape=(B, B), padding_mode=ZERO).astype(ct.bfloat16)
        acc = ct.mma(y, x, acc)
    ct.store(G, (ct.bid(1), ct.bid(0)), tile=acc)


def linear(x: DT, w: DT) -> DT:
    """x [M, K] @ w [N, K]^T"""
    y = DT.empty((x.shape[0], w.shape[0]), "f32")
    launch(_mul_nt, (ct.cdiv(w.shape[0], B), ct.cdiv(x.shape[0], B)), x, w, y)
    return y


def linear_to(x: DT, w: DT, out: DT, column: int):
    """linear(x, w) into the columns of out [M, more] from `column` on, a multiple of 64."""
    assert column % B == 0 == w.shape[0] % B
    launch(_mul_nt, (w.shape[0] // B, ct.cdiv(x.shape[0], B)), x, w, out[:, column : column + w.shape[0]])


@ct.kernel
def _add(X, Y, BH: ct.Constant[int]):
    at = (ct.bid(0), ct.bid(1))
    ct.store(Y, at, tile=ct.load(Y, at, shape=(1, BH)) + ct.load(X, at, shape=(1, BH)).astype(ct.float32))


def add(x: DT, y: DT) -> DT:
    """y += x, both [N, H]."""
    launch(_add, (x.shape[0], x.shape[1] // 256), x, y, 256)
    return y


def linear_dx(dy: DT, w: DT) -> DT:
    """The gradient for x of linear(x, w)."""
    dx = DT.empty((dy.shape[0], w.shape[1]), "f32")
    launch(_mul_nn, (ct.cdiv(w.shape[1], B), ct.cdiv(dy.shape[0], B)), dy, w, dx)
    return dx


def linear_dw(dy: DT, x: DT, grad: DT):
    """grad [N, K] += the gradient for w of linear(x, w)."""
    launch(_mul_tn, (ct.cdiv(grad.shape[1], B), ct.cdiv(grad.shape[0], B)), dy, x, grad)


# ---- sums over rows, for weights that every row uses
@ct.kernel
def _sum_rows(P, G, BH: ct.Constant[int]):
    c = ct.bid(0)
    acc = ct.load(G, (c,), shape=(BH,), padding_mode=ZERO).reshape((1, BH))
    for r in range(ct.num_tiles(P, 0, shape=(16, BH))):
        acc = acc + ct.sum(ct.load(P, (r, c), shape=(16, BH), padding_mode=ZERO), axis=0, keepdims=True)
    ct.store(G, (c,), tile=acc.reshape((BH,)))


def sum_rows(p: DT, grad: DT):
    """grad [H] += the sum of the rows of p [N, H]."""
    launch(_sum_rows, ct.cdiv(p.shape[1], 128), p, grad, 128)


# ---- RMSNorm over the last dimension: y = x / rms(x) * w
@ct.function
def _norm_back(x, w, g, n, eps):
    """(gradient for x, what each element adds to the one for w)"""
    inv = ct.rsqrt(ct.sum(x * x, axis=1, keepdims=True) / n + eps)
    along = ct.sum(x * w * g, axis=1, keepdims=True)
    return inv * w * g - x * (inv * inv * inv * along / n), x * inv * g


@ct.kernel
def _norm_bwd(X, W, DY, DX, P, eps: float, H: ct.Constant[int]):
    t = ct.bid(0)
    x = ct.load(X, (t, 0), shape=(1, H))
    w = ct.load(W, (0,), shape=(H,)).reshape((1, H))
    dx, p = _norm_back(x, w, ct.load(DY, (t, 0), shape=(1, H)), H, eps)
    ct.store(DX, (t, 0), tile=ct.load(DX, (t, 0), shape=(1, H)) + dx)
    ct.store(P, (t, 0), tile=p)


def norm_bwd(x: DT, w: DT, dy: DT, dx: DT, grad: DT, eps: float):
    """Of rmsnorm(x [N, H]) * w [H]: dx += the gradient for x, grad += that for w."""
    p = DT.empty(x.shape, "f32")
    launch(_norm_bwd, x.shape[0], x, w, dy, dx, p, eps, x.shape[1])
    sum_rows(p, grad)


# ---- queries and keys: RMSNorm per head, then RoPE
@ct.kernel
def _heads(X, W, pos, invf, Out, eps: float, HN: ct.Constant[int], D: ct.Constant[int]):
    t = ct.bid(0)
    d = ct.arange(D, dtype=ct.int32).reshape((1, D))
    h = ct.arange(HN, dtype=ct.int32).reshape((HN, 1))
    partner = (d + D // 2) % D
    p = ct.full((HN, 1), ct.load(pos, (t,), shape=()), ct.int32).astype(ct.float32)
    w = ct.load(W, (0,), shape=(D,)).reshape((1, D))
    y = _norm_rope(ct.gather(X, (t, h, d)), ct.gather(X, (t, h, partner)), w, ct.gather(W, (partner,)), d, invf, p, eps, D)
    ct.store(Out, (t, 0, 0), tile=y.reshape((1, HN, D)))


@ct.kernel
def _heads_bwd(X, W, pos, invf, DY, DX, P, eps: float, HN: ct.Constant[int], D: ct.Constant[int]):
    t = ct.bid(0)
    d = ct.arange(D, dtype=ct.int32).reshape((1, D))
    h = ct.arange(HN, dtype=ct.int32).reshape((HN, 1))
    half = D // 2
    ang = ct.load(pos, (t,), shape=()).astype(ct.float32) * ct.gather(invf, d % half)
    dy, other = ct.gather(DY, (t, h, d)), ct.gather(DY, (t, h, (d + half) % D))
    g = dy * ct.cos(ang) + ct.where(d < half, other, -other) * ct.sin(ang)        # turned back
    w = ct.load(W, (0,), shape=(D,)).reshape((1, D))
    dx, p = _norm_back(ct.gather(X, (t, h, d)), w, g, D, eps)
    ct.store(DX, (t, 0, 0), tile=dx.reshape((1, HN, D)))
    ct.store(P, (t, 0), tile=ct.sum(p, axis=0, keepdims=True))


def heads(x: DT, w: DT, pos: DT, invf: DT, eps: float) -> DT:
    """x [R, heads, D], w [D], pos [R]"""
    out = DT.empty(x.shape, "f32")
    launch(_heads, x.shape[0], x, w, pos, invf, out, eps, *x.shape[1:])
    return out


def heads_bwd(x: DT, w: DT, pos: DT, invf: DT, dy: DT, grad: DT, eps: float) -> DT:
    """The gradient for x of heads(); grad += that for w."""
    dx, p = DT.empty(x.shape, "f32"), DT.empty((x.shape[0], x.shape[2]), "f32")
    launch(_heads_bwd, x.shape[0], x, w, pos, invf, dy, dx, p, eps, *x.shape[1:])
    sum_rows(p, grad)
    return dx


# ---- convolution of a block: y[t] = (base[0] + c[t, 0]) x[t] + (base[1] + c[t, 1]) x[t - 1], see kernels/dflash2.py
@ct.kernel
def _conv_bwd(X, C, BASE, DY, DX, DC, P, side: ct.Constant[int], H: ct.Constant[int], G: ct.Constant[int]):
    t = ct.bid(0)
    first, last = t % BLOCK == 0, t % BLOCK == BLOCK - 1
    x = ct.load(X, (t, 0), shape=(1, H))
    before = ct.where(first, 0.0, ct.load(X, (ct.maximum(t - 1, 0), 0), shape=(1, H)))
    dy = ct.load(DY, (t, 0), shape=(1, H))
    after_row = ct.where(last, t, t + 1)
    after = ct.where(last, 0.0, ct.load(DY, (after_row, 0), shape=(1, H)))
    dx = ct.zeros((1, H), ct.float32)
    for j in ct.static_iter(range(2)):
        row, g = (t, dy) if j == 0 else (after_row, after)
        c = ct.load(C, (row, 2 * side + j), shape=(1, G))
        c = ct.broadcast_to(c.reshape((G, 1)), (G, H // G)).reshape((1, H))
        dx = dx + (ct.load(BASE, (side, j, 0), shape=(1, 1, H)).reshape((1, H)) + c) * g
        p = dy * (x if j == 0 else before)
        ct.store(P, (t, j), tile=p)
        ct.store(DC, (t, 2 * side + j), tile=ct.sum(p.reshape((G, H // G)), axis=1).reshape((1, G)))
    ct.store(DX, (t, 0), tile=dx)


def conv_bwd(x: DT, c: DT, base: DT, side: int, dy: DT, dc: DT, grad: DT) -> DT:
    """The gradient for x [N, H]. dc [N, 4 G]: receives that for the columns of c of this side. grad [2, 2, H] += for base."""
    N, H = x.shape
    dx, p = DT.empty((N, H), "f32"), DT.empty((N, 2 * H), "f32")
    launch(_conv_bwd, N, x, c, base, dy, dx, dc, p, side, H, c.shape[1] // 4)
    sum_rows(p, grad[side].view(2 * H))
    return dx


# ---- attention. HQ: query heads of a key/value head. A query tile is the tokens of a block times its HQ heads.
@ct.function
def _context_mask(i, r, lo, hi, WIN):
    """Which context rows i the tokens r of a block see (the block begins at the position after row hi - 1)."""
    return (i >= lo) & (i < hi) & (i > hi + r - WIN)


@ct.function
def _keys(K, c, h, n: ct.Constant[int], D: ct.Constant[int]):
    return ct.load(K, (c, h, 0), shape=(n, 1, D), padding_mode=ZERO).reshape((n, D)).astype(ct.bfloat16)


@ct.kernel
def _attention(Q, K, V, KC, VC, SPAN, Out, LSE, scale: float, HQ: ct.Constant[int], D: ct.Constant[int], WIN: ct.Constant[int]):
    a, h = ct.bid(0), ct.bid(1)
    BQ = BLOCK * HQ
    r = ct.arange(BQ, dtype=ct.int32).reshape((BQ, 1)) // HQ
    q = ct.load(Q, (a, h, 0), shape=(BLOCK, HQ, D)).reshape((BQ, D)).astype(ct.bfloat16)
    lo, hi = ct.load(SPAN, (a, 0), shape=()), ct.load(SPAN, (a, 1), shape=())
    lo = ct.maximum(lo, hi - WIN)
    m, l, acc = ct.full((BQ, 1), NEG, ct.float32), ct.zeros((BQ, 1), ct.float32), ct.zeros((BQ, D), ct.float32)
    if hi > lo:
        for c in range(lo // B, (hi + B - 1) // B):
            i = (c * B + ct.arange(B, dtype=ct.int32)).reshape((1, B))
            m, l, acc = _attend(q, _keys(KC, c, h, B, D), _keys(VC, c, h, B, D), _context_mask(i, r, lo, hi, WIN), scale, m, l, acc,
                                BQ, B)
    own = ct.arange(BLOCK, dtype=ct.int32).reshape((1, BLOCK)) <= r
    m, l, acc = _attend(q, _keys(K, a, h, BLOCK, D), _keys(V, a, h, BLOCK, D), own, scale, m, l, acc, BQ, BLOCK)
    ct.store(Out, (a, h, 0), tile=(acc / l).reshape((BLOCK, HQ, D)))
    ct.store(LSE, (a, h, 0), tile=(m + ct.log(l)).reshape((1, 1, BQ)))


@ct.function
def _score_grad(q, k, v, ok, lse, dy, dyy, scale, BQ, BK):
    """(attention probabilities, gradient for the scores q k^T) of a tile of keys; dyy: sum of dy * output per query"""
    s = ct.mma(q, ct.transpose(k), ct.zeros((BQ, BK), ct.float32)) * scale
    p = ct.where(ok, ct.exp(s - lse), 0.0)
    e = ct.mma(dy, ct.transpose(v), ct.zeros((BQ, BK), ct.float32)) - dyy
    return p.astype(ct.bfloat16), (p * e * scale).astype(ct.bfloat16)


@ct.kernel
def _attention_bwd(Q, K, V, KC, VC, SPAN, Out, LSE, DY, DQ, DK, DV, scale: float, HQ: ct.Constant[int], D: ct.Constant[int],
                   WIN: ct.Constant[int]):
    a, h = ct.bid(0), ct.bid(1)
    BQ = BLOCK * HQ
    r = ct.arange(BQ, dtype=ct.int32).reshape((BQ, 1)) // HQ
    q = ct.load(Q, (a, h, 0), shape=(BLOCK, HQ, D)).reshape((BQ, D)).astype(ct.bfloat16)
    y = ct.load(Out, (a, h, 0), shape=(BLOCK, HQ, D)).reshape((BQ, D))
    dy = ct.load(DY, (a, h, 0), shape=(BLOCK, HQ, D)).reshape((BQ, D))
    dyy = ct.sum(dy * y, axis=1, keepdims=True)
    dy = dy.astype(ct.bfloat16)
    lse = ct.load(LSE, (a, h, 0), shape=(1, 1, BQ)).reshape((BQ, 1))
    lo, hi = ct.load(SPAN, (a, 0), shape=()), ct.load(SPAN, (a, 1), shape=())
    lo = ct.maximum(lo, hi - WIN)
    dq = ct.zeros((BQ, D), ct.float32)
    if hi > lo:
        for c in range(lo // B, (hi + B - 1) // B):
            i = (c * B + ct.arange(B, dtype=ct.int32)).reshape((1, B))
            k = _keys(KC, c, h, B, D)
            _, ds = _score_grad(q, k, _keys(VC, c, h, B, D), _context_mask(i, r, lo, hi, WIN), lse, dy, dyy, scale, BQ, B)
            dq = ct.mma(ds, k, dq)
    own = ct.arange(BLOCK, dtype=ct.int32).reshape((1, BLOCK)) <= r
    k = _keys(K, a, h, BLOCK, D)
    p, ds = _score_grad(q, k, _keys(V, a, h, BLOCK, D), own, lse, dy, dyy, scale, BQ, BLOCK)
    dq = ct.mma(ds, k, dq)
    zero = ct.zeros((BLOCK, D), ct.float32)
    ct.store(DQ, (a, h, 0), tile=dq.reshape((BLOCK, HQ, D)))
    ct.store(DK, (a, h, 0), tile=ct.mma(ct.transpose(ds), q, zero).reshape((BLOCK, 1, D)))
    ct.store(DV, (a, h, 0), tile=ct.mma(ct.transpose(p), dy, zero).reshape((BLOCK, 1, D)))


@ct.kernel
def _attention_bwd_context(Q, KC, VC, SPAN, Out, LSE, DY, DKC, DVC, blocks: int, scale: float, HQ: ct.Constant[int],
                           D: ct.Constant[int], WIN: ct.Constant[int]):
    c, h = ct.bid(0), ct.bid(1)
    BQ = BLOCK * HQ
    r = ct.arange(BQ, dtype=ct.int32).reshape((BQ, 1)) // HQ
    i = (c * B + ct.arange(B, dtype=ct.int32)).reshape((1, B))
    k, v = _keys(KC, c, h, B, D), _keys(VC, c, h, B, D)
    dk, dv = ct.zeros((B, D), ct.float32), ct.zeros((B, D), ct.float32)
    for a in range(blocks):
        lo, hi = ct.load(SPAN, (a, 0), shape=()), ct.load(SPAN, (a, 1), shape=())
        lo = ct.maximum(lo, hi - WIN)
        if (lo < (c + 1) * B) & (hi > c * B):
            q = ct.load(Q, (a, h, 0), shape=(BLOCK, HQ, D)).reshape((BQ, D)).astype(ct.bfloat16)
            dy = ct.load(DY, (a, h, 0), shape=(BLOCK, HQ, D)).reshape((BQ, D))
            dyy = ct.sum(dy * ct.load(Out, (a, h, 0), shape=(BLOCK, HQ, D)).reshape((BQ, D)), axis=1, keepdims=True)
            dy = dy.astype(ct.bfloat16)
            lse = ct.load(LSE, (a, h, 0), shape=(1, 1, BQ)).reshape((BQ, 1))
            p, ds = _score_grad(q, k, v, _context_mask(i, r, lo, hi, WIN), lse, dy, dyy, scale, BQ, B)
            dk = ct.mma(ct.transpose(ds), q, dk)
            dv = ct.mma(ct.transpose(p), dy, dv)
    ct.store(DKC, (c, h, 0), tile=dk.reshape((B, 1, D)))
    ct.store(DVC, (c, h, 0), tile=dv.reshape((B, 1, D)))


def attention(q: DT, k: DT, v: DT, kc: DT, vc: DT, span: DT, window: int) -> tuple[DT, DT]:
    """Each block's queries q [N, H, D] over its context kc, vc [T, Hkv, D] (T a multiple of 64) and over the keys k, v
    [N, Hkv, D] of its own tokens up to each. -> (output [N, H, D], log of the sums of the softmax, for the backward pass)"""
    N, H, D = q.shape
    Hkv = k.shape[1]
    out, lse = DT.empty(q.shape, "f32"), DT.empty((N // BLOCK, Hkv, BLOCK * H // Hkv), "f32")
    launch(_attention, (N // BLOCK, Hkv), q, k, v, kc, vc, span, out, lse, D ** -0.5, H // Hkv, D, window)
    return out, lse


def attention_bwd(q, k, v, kc, vc, span, window, out, lse, dy) -> tuple[DT, ...]:
    """The gradients for q, k, v, kc and vc."""
    N, H, D = q.shape
    Hkv, scale = k.shape[1], D ** -0.5
    dq, dk, dv, dkc, dvc = (DT.empty(x.shape, "f32") for x in (q, k, v, kc, vc))
    launch(_attention_bwd, (N // BLOCK, Hkv), q, k, v, kc, vc, span, out, lse, dy, dq, dk, dv, scale, H // Hkv, D, window)
    launch(_attention_bwd_context, (kc.shape[0] // B, Hkv), q, kc, vc, span, out, lse, dy, dkc, dvc, N // BLOCK, scale, H // Hkv,
           D, window)
    return dq, dk, dv, dkc, dvc


# ---- silu(gate) * up
@ct.kernel
def _silu_mul_bwd(GU, DY, DGU, cols: int, BI: ct.Constant[int]):
    t, c = ct.bid(0), ct.bid(1)
    up = cols // BI + c
    g, u = ct.load(GU, (t, c), shape=(1, BI)), ct.load(GU, (t, up), shape=(1, BI))
    dy = ct.load(DY, (t, c), shape=(1, BI))
    sig = 1.0 / (1.0 + ct.exp(-g))
    ct.store(DGU, (t, c), tile=dy * u * sig * (1.0 + g * (1.0 - sig)))
    ct.store(DGU, (t, up), tile=dy * g * sig)


def silu_mul_bwd(gate_up: DT, dy: DT) -> DT:
    """The gradient for gate_up [N, 2 I] of silu(gate) * up; I a multiple of 512."""
    out = DT.empty(gate_up.shape, "f32")
    launch(_silu_mul_bwd, (dy.shape[0], dy.shape[1] // 512), gate_up, dy, out, dy.shape[1], 512)
    return out


# ---- losses. The teacher of a row: TC [N, K] columns of the logits (-1: none) and TP [N, K] their probabilities.
K_TEACHER, K_CAND, RANK = 32, 16, 256
STATS = 6           # of a row: unary loss, selector loss, acceptance probability and own probability of the choice, whether
                    # the teacher's best token is a candidate, and is the choice


@ct.kernel
def _log_sum(L, Out, BV: ct.Constant[int]):
    t = ct.bid(0)
    m, l = ct.full((8, 1), NEG, ct.float32), ct.zeros((8, 1), ct.float32)
    for c in range(ct.num_tiles(L, 1, shape=(8, BV))):
        x = ct.load(L, (t, c), shape=(8, BV))
        new = ct.maximum(m, ct.max(x, axis=1, keepdims=True))
        l = l * ct.exp(m - new) + ct.sum(ct.exp(x - new), axis=1, keepdims=True)
        m = new
    ct.store(Out, (t,), tile=(m + ct.log(l)).reshape((8,)))


@ct.function
def _selector(CV, CI, ids, TC, TP, prev, S, Before, After, t):
    """(scores' softmax, the teacher's probabilities of the candidates [K_CAND, 1], tokens, before, after, s)"""
    r = ct.arange(RANK, dtype=ct.int32)
    col = ct.load(CI, (t, 0), shape=(1, K_CAND)).reshape((K_CAND, 1))
    tc = ct.load(TC, (t, 0), shape=(1, K_TEACHER))
    tp = ct.load(TP, (t, 0), shape=(1, K_TEACHER))
    want = ct.sum(ct.where(tc == col, tp, 0.0), axis=1, keepdims=True)
    token = ct.gather(ids, col)
    b = ct.gather(Before, (ct.load(prev, (t,), shape=()), r)).reshape((1, RANK))
    a = ct.gather(After, (token, r.reshape((1, RANK))))
    s = ct.load(S, (t, 0), shape=(1, RANK))
    z = ct.load(CV, (t, 0), shape=(1, K_CAND)).reshape((K_CAND, 1)) + ct.sum(a * b * s, axis=1, keepdims=True)
    e = ct.exp(z - ct.max(z))
    return e / ct.sum(e), want, token, b, a, s


@ct.function
def _put(Out, t, j, x):
    ct.store(Out, (t, j), tile=ct.reshape(x, (1, 1)).astype(ct.float32))


@ct.kernel
def _stats(L, LSE, CV, CI, ids, TC, TP, prev, S, Before, After, Out):
    t = ct.bid(0)
    q, want, _, _, _, _ = _selector(CV, CI, ids, TC, TP, prev, S, Before, After, t)
    tc, tp = ct.load(TC, (t, 0), shape=(1, K_TEACHER)).reshape((K_TEACHER,)), ct.load(TP, (t, 0), shape=(1, K_TEACHER))
    lp = ct.gather(L, (t, ct.maximum(tc, 0))) - ct.load(LSE, (t,), shape=())
    unary = -ct.sum(ct.where(tc >= 0, tp.reshape((K_TEACHER,)) * lp, 0.0))
    chosen = ct.arange(K_CAND, dtype=ct.int32).reshape((K_CAND, 1)) == ct.argmax(q.reshape((K_CAND,)), axis=0)
    top = ct.max(tp)
    accept = ct.sum(ct.where(chosen, want, 0.0))
    selector = -ct.sum(want * ct.log(ct.maximum(q, 1e-30)))
    among, right = ct.where(ct.max(want) >= top, 1.0, 0.0), ct.where(accept >= top, 1.0, 0.0)
    _put(Out, t, 0, unary)
    _put(Out, t, 1, selector)
    _put(Out, t, 2, accept)
    _put(Out, t, 3, ct.max(q))
    _put(Out, t, 4, among)
    _put(Out, t, 5, right)


@ct.kernel
def _selector_bwd(CV, CI, ids, TC, TP, prev, S, Before, After, weight, DCV, DS, GB, GA, share: float):
    t = ct.bid(0)
    w = ct.load(weight, (t,), shape=()) * share
    q, want, token, b, a, s = _selector(CV, CI, ids, TC, TP, prev, S, Before, After, t)
    dz = w * (ct.sum(want) * q - want)
    along = ct.sum(dz * a, axis=0, keepdims=True)
    ct.store(DCV, (t, 0), tile=dz.reshape((1, K_CAND)))
    ct.store(DS, (t, 0), tile=along * b)
    if w > 0.0:
        r = ct.arange(RANK, dtype=ct.int32)
        ct.atomic_add(GB, (ct.load(prev, (t,), shape=()), r), (along * s).reshape((RANK,)))
        ct.atomic_add(GA, (token, r.reshape((1, RANK))), dz * b * s)


@ct.kernel
def _unary_grad(L, LSE, TC, TP, weight, BV: ct.Constant[int]):
    t, c = ct.bid(0), ct.bid(1)
    lse = ct.load(LSE, (t,), shape=(8,)).reshape((8, 1))
    mass = ct.sum(ct.where(ct.load(TC, (t, 0), shape=(8, K_TEACHER)) >= 0, ct.load(TP, (t, 0), shape=(8, K_TEACHER)), 0.0), axis=1,
                  keepdims=True)
    w = ct.load(weight, (t,), shape=(8,)).reshape((8, 1))
    ct.store(L, (t, c), tile=w * mass * ct.exp(ct.load(L, (t, c), shape=(8, BV)) - lse))


@ct.kernel
def _add_sparse(L, C, P, weight, K: ct.Constant[int], MINUS: ct.Constant[bool]):
    t = ct.bid(0)
    c = ct.load(C, (t, 0), shape=(1, K)).reshape((K,))
    x = ct.load(P, (t, 0), shape=(1, K)).reshape((K,))
    if MINUS:
        x = -x * ct.load(weight, (t,), shape=())
    at = ct.maximum(c, 0)
    ct.scatter(L, (t, at), ct.gather(L, (t, at)) + x, mask=c >= 0)


def log_sum(logits: DT) -> DT:
    """Of each row of logits [N, V], N a multiple of 8 and V of 1,024: log(sum(exp))."""
    out = DT.empty((logits.shape[0],), "f32")
    launch(_log_sum, logits.shape[0] // 8, logits, out, 1024)
    return out


def loss_stats(logits, lse, values, columns, ids, tc, tp, prev, s, before, after) -> DT:
    """[N, STATS]. values, columns [N, K_CAND]: the candidates; ids: token of each column; prev [N]: the token before each row's
    target; s [N, RANK]: the projected output; before, after [vocabulary, RANK]: the selector's tables."""
    out = DT.empty((logits.shape[0], STATS), "f32")
    launch(_stats, logits.shape[0], logits, lse, values, columns, ids, tc, tp, prev, s, before, after, out)
    return out


def loss_bwd(logits, lse, values, columns, ids, tc, tp, prev, s, before, after, weight, share, grad_before, grad_after) -> DT:
    """Of sum(weight * (unary + share * selector)): logits becomes its gradient; returns that for s."""
    N = logits.shape[0]
    dv, ds = DT.empty(values.shape, "f32"), DT.empty(s.shape, "f32")
    launch(_selector_bwd, N, values, columns, ids, tc, tp, prev, s, before, after, weight, dv, ds, grad_before, grad_after, share)
    launch(_unary_grad, (N // 8, logits.shape[1] // 1024), logits, lse, tc, tp, weight, 1024)
    launch(_add_sparse, N, logits, tc, tp, weight, K_TEACHER, True)
    launch(_add_sparse, N, logits, columns, dv, weight, K_CAND, False)
    return ds


# ---- optimizer
@ct.kernel
def _square_sum(G, Out, i: int, R: ct.Constant[int], C: ct.Constant[int]):
    g = ct.load(G, (ct.bid(0), ct.bid(1)), shape=(R, C), padding_mode=ZERO)
    ct.atomic_add(Out, (ct.full((1,), i, ct.int32),), ct.sum(g * g).reshape((1,)))


def square_sum(g: DT, out: DT, i: int):
    """out[i] += the sum of the squares of g [R, C]."""
    launch(_square_sum, (ct.cdiv(g.shape[0], 16), ct.cdiv(g.shape[1], 256)), g, out, i, 16, 256)


@ct.kernel
def _adam(W, G, M, V, W0, E, lr: float, clip: float, b1: float, b2: float, c1: float, c2: float, pull: float, decay: float,
          R: ct.Constant[int], C: ct.Constant[int], LAZY: ct.Constant[bool]):
    at = (ct.bid(0), ct.bid(1))
    w, g = ct.load(W, at, shape=(R, C), padding_mode=ZERO), ct.load(G, at, shape=(R, C), padding_mode=ZERO) * clip
    m, v = ct.load(M, at, shape=(R, C), padding_mode=ZERO), ct.load(V, at, shape=(R, C), padding_mode=ZERO)
    w0 = ct.load(W0, at, shape=(R, C), padding_mode=ZERO).astype(ct.float32)
    m_new, v_new = b1 * m + (1.0 - b1) * g, b2 * v + (1.0 - b2) * g * g
    w_new = w - lr * (m_new * c1 / (ct.sqrt(v_new * c2) + 1e-8) + pull * (w - w0))
    if LAZY:
        used = ct.max(ct.abs(g), axis=1, keepdims=True) > 0.0
        w_new, m_new, v_new = ct.where(used, w_new, w), ct.where(used, m_new, m), ct.where(used, v_new, v)
    e = ct.load(E, at, shape=(R, C), padding_mode=ZERO)
    ct.store(W, at, tile=w_new)
    ct.store(M, at, tile=m_new)
    ct.store(V, at, tile=v_new)
    ct.store(E, at, tile=e + (1.0 - decay) * (w_new - e))
    ct.store(G, at, tile=ct.zeros((R, C), ct.float32))


def adam(w: DT, g: DT, m: DT, v: DT, start: DT, average: DT, step: int, lr: float, clip: float, betas: tuple[float, float],
         pull: float, decay: float, lazy: bool):
    """A step of Adam for w [R, C], which also pulls it towards `start` (bf16), updates its moving average and clears g.
    lazy: rows without a gradient stay as they are (tables with a row per token)."""
    b1, b2 = betas
    launch(_adam, (ct.cdiv(w.shape[0], 16), ct.cdiv(w.shape[1], 256)), w, g, m, v, start, average, lr, clip, b1, b2,
           1 / (1 - b1 ** step), 1 / (1 - b2 ** step), pull, decay, 16, 256, lazy)
