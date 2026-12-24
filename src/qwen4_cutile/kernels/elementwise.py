import cuda.tile as ct

from qwen4_cutile.kernels.common import next_pow2
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.tensor import DeviceTensor

ZERO = ct.PaddingMode.ZERO


@ct.kernel
def _embedding(ids, E, Out, BH: ct.Constant[int]):
    t = ct.bid(0)
    c = ct.bid(1)
    tok = ct.load(ids, (t,), shape=())
    row = ct.load(E, (tok, c), shape=(1, BH))
    ct.store(Out, (t, c), tile=row)


@ct.kernel
def _embedding_w8(ids, E, ST, Out, BH: ct.Constant[int], G: ct.Constant[int]):
    """Row of an int8 gemm.QWeight table, dequantized (ST [H / G, vocab] scales)."""
    t = ct.bid(0)
    c = ct.bid(1)
    tok = ct.load(ids, (t,), shape=())
    g = (c * BH + ct.arange(BH, dtype=ct.int32)) // G
    s = ct.gather(ST, (g, tok)).reshape((1, BH))
    row = ct.load(E, (tok, c), shape=(1, BH)).astype(ct.float32) * s
    ct.store(Out, (t, c), tile=row.astype(Out.dtype))


def embedding(ids: DeviceTensor, table, out: DeviceTensor, BH: int = 512):
    """out[t] = table[ids[t]]; table is a DeviceTensor or an int8 gemm.QWeight (rows dequantized)."""
    T, H = out.shape
    if hasattr(table, "scale"):
        from qwen4_cutile.kernels.gemm import GROUP
        launch(_embedding_w8, (T, ct.cdiv(H, BH)), ids, table.q, table.scale, out, BH, GROUP)
    else:
        launch(_embedding, (T, ct.cdiv(H, BH)), ids, table, out, BH)
    return out


@ct.kernel
def _silu_mul(G, U, Out, BI: ct.Constant[int]):
    t = ct.bid(0)
    c = ct.bid(1)
    g = ct.load(G, (t, c), shape=(1, BI), padding_mode=ZERO).astype(ct.float32)
    u = ct.load(U, (t, c), shape=(1, BI), padding_mode=ZERO).astype(ct.float32)
    y = g / (1.0 + ct.exp(-g)) * u
    ct.store(Out, (t, c), tile=y.astype(Out.dtype))


def silu_mul(gate_up: DeviceTensor, out: DeviceTensor):
    """out = silu(gate_up[:, :I]) * gate_up[:, I:]"""
    T, I = out.shape
    BI = 1024
    launch(_silu_mul, (T, ct.cdiv(I, BI)), gate_up[:, :I], gate_up[:, I:], out, BI)
    return out
