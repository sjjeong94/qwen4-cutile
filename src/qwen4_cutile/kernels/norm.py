import cuda.tile as ct

from qwen4_cutile.kernels.common import next_pow2
from qwen4_cutile.kernels.gemm import GROUP, q8
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO


@ct.function
def _store_q8(y, Q, SX, r, BH):
    """Also store the row y (1, BH) as W8A8 activations (gemm.QAct) at row r."""
    q, s = q8(y.astype(ct.float32).reshape((BH // GROUP, GROUP)))
    ct.store(Q, (r, 0), tile=q.astype(ct.int8).reshape((1, BH)))
    ct.store(SX, (r, 0), tile=s.reshape((1, BH // GROUP)))


@ct.kernel
def _rmsnorm(X, W, Out, Q, SX, n: int, eps: float, offset: float, BH: ct.Constant[int], QA: ct.Constant[bool]):
    r = ct.bid(0)
    x = ct.load(X, (r, 0), shape=(1, BH), padding_mode=ZERO).astype(ct.float32)
    w = ct.load(W, (0,), shape=(BH,), padding_mode=ZERO).astype(ct.float32)
    inv = ct.rsqrt(ct.sum(x * x) / n + eps)
    y = (x * inv * (w + offset)).astype(Out.dtype)
    ct.store(Out, (r, 0), tile=y)
    if QA:
        _store_q8(y, Q, SX, r, BH)


@ct.kernel
def _add_rmsnorm(X, Res, W, Out, Q, SX, n: int, eps: float, offset: float, BH: ct.Constant[int],
                 QA: ct.Constant[bool]):
    r = ct.bid(0)
    x = ct.load(X, (r, 0), shape=(1, BH), padding_mode=ZERO).astype(ct.float32)
    res = ct.load(Res, (r, 0), shape=(1, BH), padding_mode=ZERO).astype(ct.float32)
    h = (x + res).astype(Res.dtype)
    ct.store(Res, (r, 0), tile=h)
    hf = h.astype(ct.float32)
    w = ct.load(W, (0,), shape=(BH,), padding_mode=ZERO).astype(ct.float32)
    inv = ct.rsqrt(ct.sum(hf * hf) / n + eps)
    y = (hf * inv * (w + offset)).astype(Out.dtype)
    ct.store(Out, (r, 0), tile=y)
    if QA:
        _store_q8(y, Q, SX, r, BH)


def _qargs(qa, out):
    """(Q, SX) kernel arguments for an optional gemm.QAct output (dummies otherwise)."""
    return (qa.q, qa.sx) if qa is not None else (out, out)


def rmsnorm(x: DeviceTensor, w: DeviceTensor, out: DeviceTensor, eps: float, offset: float = 1.0, qa=None):
    """qa: optional gemm.QAct [R, H] that also receives out as W8A8 activations."""
    R, H = x.shape
    BH = next_pow2(H)
    assert qa is None or BH % GROUP == 0
    launch(_rmsnorm, R, x, w, out, *_qargs(qa, out), H, eps, offset, BH, qa is not None)
    return out


def add_rmsnorm(x: DeviceTensor, residual: DeviceTensor, w: DeviceTensor, out: DeviceTensor,
                eps: float, offset: float = 1.0, qa=None):
    """residual += x (in place); out = rmsnorm(residual). qa: as in rmsnorm."""
    R, H = x.shape
    launch(_add_rmsnorm, R, x, residual, w, out, *_qargs(qa, out), H, eps, offset, next_pow2(H), qa is not None)
    return out


@ct.kernel
def _rmsnorm_gated(O, Z, W, Out, Q, SX, eps: float, Hv: ct.Constant[int], D: ct.Constant[int],
                   QA: ct.Constant[bool], SIGMOID: ct.Constant[bool]):
    t = ct.bid(0)
    o = ct.load(O, (t, 0, 0), shape=(1, Hv, D)).astype(ct.float32)
    z = ct.load(Z, (t, 0, 0), shape=(1, Hv, D)).astype(ct.float32)
    w = ct.load(W, (0,), shape=(D,)).astype(ct.float32)
    inv = ct.rsqrt(ct.sum(o * o, axis=2, keepdims=True) / D + eps)
    # HF RMSNormGated: weight * norm(x).to(bf16), then * silu(gate)
    y = w * (o * inv).astype(ct.bfloat16).astype(ct.float32)
    if SIGMOID:   # Qwen4 (output_gate_type "sigmoid")
        y = (y / (1.0 + ct.exp(-z))).astype(Out.dtype)
    else:
        y = (y * (z / (1.0 + ct.exp(-z)))).astype(Out.dtype)
    ct.store(Out, (t, 0, 0), tile=y)
    if QA:   # one group per head (D == GROUP)
        q, s = q8(y.astype(ct.float32))
        ct.store(Q, (t, 0, 0), tile=q.astype(ct.int8))
        ct.store(SX, (t, 0), tile=s.reshape((1, Hv)))


def rmsnorm_gated(o: DeviceTensor, z: DeviceTensor, w: DeviceTensor, out: DeviceTensor, eps: float, qa=None,
                  sigmoid: bool = False):
    """o, z, out: [T, Hv, D] (z may be strided). out = rmsnorm(o) * w * silu(z) (sigmoid(z) if sigmoid).
    qa: optional gemm.QAct [T, Hv * D] that also receives out as W8A8 activations."""
    T, Hv, D = o.shape
    assert qa is None or D == GROUP
    q = (qa.q.view(T, Hv, D), qa.sx) if qa is not None else (out, out)
    launch(_rmsnorm_gated, T, o, z, w, out, *q, eps, Hv, D, qa is not None, sigmoid)
    return out
