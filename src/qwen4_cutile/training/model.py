"""The DFlash2 draft model for training: forward and backward pass for blocks of a batch, and its optimizer.

The same computation as model/dflash2.py, but with f32 weights instead of int8 and for many blocks at once, which share the
keys and values of their context. There is no automatic differentiation: each step of `forward` leaves what its counterpart
in `backward` needs on a tape. The main model's hidden states come projected (`fc`), so `fc` and `hidden_norm` stay as they are.
"""

import json
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from qwen4_cutile.kernels import dflash2 as serving
from qwen4_cutile.kernels import elementwise, norm
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, f32_to_bf16
from qwen4_cutile.runtime.tensor import DeviceTensor as DT
from qwen4_cutile.training import kernels as K

FROZEN = ("fc.weight", "hidden_norm.weight")
SELECTOR = "candidate_selector."
TABLES = (SELECTOR + "predecessor_codebook", SELECTOR + "successor_codebook")


@dataclass
class Batch:
    """Blocks of several samples. Everything is on the host."""
    context: np.ndarray     # [T, H] bf16 bits: the projected hidden states of the samples, T a multiple of 64
    positions: np.ndarray   # [T]: of the context rows
    spans: np.ndarray       # [A, 2]: first context row of each block and their end
    starts: np.ndarray      # [A]: position of each block's first token
    tokens: np.ndarray      # [A, 8]: the text from there on: the last token known, then those to propose (0 past the end)
    top_ids: np.ndarray     # [A, 8, k]: the main model's likely tokens in place of each (row 0 is not used)
    top_p: np.ndarray       # [A, 8, k]: their probabilities, 0 where there is nothing to learn


class Model:
    def __init__(self, model_dir, embed: np.ndarray, head: np.ndarray, head_ids: np.ndarray, train: bool = True):
        """embed: the main model's embedding table, head: the rows of its LM head for the tokens head_ids (a multiple of 1,024
        of them), both bf16 bits."""
        self.dir = Path(model_dir)
        self.config = c = json.loads((self.dir / "config.json").read_text())
        self.H, self.D, self.eps = c["hidden_size"], c["head_dim"], c["rms_norm_eps"]
        self.layers, self.window = c["num_hidden_layers"], c["sliding_window"]
        self.source = st = SafetensorsDir(self.dir)
        self.names = [k for k in st.keys() if k not in FROZEN]
        self.w = {k: DT.from_numpy(st.get_f32(k)) for k in self.names}
        self.hidden_norm = DT.from_numpy(np.array(st.get("hidden_norm.weight")), "bf16")
        zeros = lambda: {k: DT.zeros(w.shape, "f32") for k, w in self.w.items()}
        if train:
            self.grad, self.m, self.v = zeros(), zeros(), zeros()
            self.start = {k: DT.from_numpy(np.array(st.get(k)), "bf16") for k in self.names}
            self.average = {k: DT.from_numpy(st.get_f32(k)) for k in self.names}
        self.updates = 0
        self.embed, self.mask = embed, np.array(embed[c["dflash_config"]["mask_token_id"]])
        self.head, self.head_ids = DT.from_numpy(np.ascontiguousarray(head), "bf16"), DT.from_numpy(np.asarray(head_ids, np.int32))
        assert len(head_ids) % 1024 == 0
        self.column = np.full(len(embed), -1, np.int32)
        self.column[head_ids] = np.arange(len(head_ids))
        self.inv_freq = DT.from_numpy((c["rope_theta"] ** (-np.arange(0, self.D, 2) / self.D)).astype(np.float32))

    # ---- forward
    def forward(self, b: Batch) -> np.ndarray:
        """-> [A, 8, K.STATS] on the host; row 0 of each block means nothing."""
        w, eps, t = self.w, self.eps, {}
        A, H = len(b.spans), self.H
        N = A * K.BLOCK
        assert len(b.context) % K.B == 0
        new = lambda *shape: DT.empty(shape, "f32")
        norm_ = lambda x, k: norm.rmsnorm(x, k, new(*x.shape), eps, offset=0.0)
        t["hc"] = norm_(DT.from_numpy(b.context, "bf16", sync=False), self.hidden_norm)
        info = np.zeros((N, 8), np.int32)
        info[:, 0] = np.tile(np.arange(K.BLOCK), A)
        t["info"], t["span"] = DT.from_numpy(info), DT.from_numpy(b.spans.astype(np.int32))
        t["pc"] = DT.from_numpy(b.positions.astype(np.int32))
        t["pb"] = DT.from_numpy((b.starts[:, None] + np.arange(K.BLOCK)).astype(np.int32).reshape(-1))
        x = np.tile(self.mask, (N, 1))
        x[:: K.BLOCK] = self.embed[b.tokens[:, 0]]
        r = elementwise_f32(DT.from_numpy(x, "bf16"))
        h = norm_(r, w["layers.0.input_layernorm.weight"])
        t["res"] = [r]
        for i in range(self.layers):
            h = self._attention(t, i, h)
            h = self._mlp(t, i, h)
        t["h"] = h
        t["s"] = K.linear(h, w[SELECTOR + "hidden_projection.weight"])
        t["logits"] = K.linear(h, self.head)
        t["cv"], t["ci"] = serving.top(t["logits"], N, K.K_CAND)
        columns, p = np.full((N, K.K_TEACHER), -1, np.int32), np.zeros((N, K.K_TEACHER), np.float32)
        k = b.top_ids.shape[2]
        columns[:, :k], p[:, :k] = self.column[b.top_ids].reshape(N, k), b.top_p.reshape(N, k)
        columns[p == 0] = -1
        before = np.zeros_like(b.tokens)
        before[:, 1:] = b.tokens[:, :-1]
        t["teacher"] = DT.from_numpy(columns), DT.from_numpy(p), DT.from_numpy(before.astype(np.int32).reshape(-1))
        t["lse"] = K.log_sum(t["logits"])
        self.tape = t
        return K.loss_stats(*self._loss_args(t)).numpy().reshape(A, K.BLOCK, K.STATS)

    def _loss_args(self, t):
        return (t["logits"], t["lse"], t["cv"], t["ci"], self.head_ids, *t["teacher"], t["s"], *(self.w[x] for x in TABLES))

    def _step_residual(self, t, y, c, conv, weight):
        """residual += the convolved output y of a sublayer -> its norm, the input of the next one"""
        r = DT.empty(y.shape, "f32").copy_(t["res"][-1])
        out = serving.conv_add_norm(y, c, self.w[conv + "base_kernel"], t["info"], r, weight, DT.empty(y.shape, "f32"), self.eps)
        t["res"].append(r)
        return out

    def _attention(self, t, i, h):
        w, p = self.w, f"layers.{i}."
        a, conv = p + "self_attn.", p + "attention_conv."
        c = K.linear(h, w[conv + "kernel_projection.weight"])
        x = serving.conv(h, c, w[conv + "base_kernel"], t["info"], DT.empty(h.shape, "f32"))
        split = lambda y: y.view(y.shape[0], -1, self.D)
        q, k, v = (split(K.linear(x, w[a + n + "_proj.weight"])) for n in "qkv")
        kc, vc = (split(K.linear(t["hc"], w[a + n + "_proj.weight"])) for n in "kv")
        turned = [K.heads(y, w[a + n + "_norm.weight"], pos, self.inv_freq, self.eps)
                  for y, n, pos in ((q, "q", t["pb"]), (k, "k", t["pb"]), (kc, "k", t["pc"]))]
        y, lse = K.attention(turned[0], turned[1], v, turned[2], vc, t["span"], self.window)
        o = K.linear(y.view(y.shape[0], -1), w[a + "o_proj.weight"])
        t["attn", i] = h, c, x, (q, k, kc), turned, v, vc, y, lse, o
        return self._step_residual(t, o, c, conv, w[p + "post_attention_layernorm.weight"])

    def _mlp(self, t, i, h):
        w, p = self.w, f"layers.{i}."
        m, conv = p + "mlp.", p + "mlp_conv."
        c = K.linear(h, w[conv + "kernel_projection.weight"])
        x = serving.conv(h, c, w[conv + "base_kernel"], t["info"], DT.empty(h.shape, "f32"))
        I = w[m + "gate_proj.weight"].shape[0]
        gu = DT.empty((x.shape[0], 2 * I), "f32")
        for j, n in enumerate(("gate", "up")):
            K.linear_to(x, w[m + n + "_proj.weight"], gu, j * I)
        y = elementwise.silu_mul(gu, DT.empty((x.shape[0], I), "f32"))
        o = K.linear(y, w[m + "down_proj.weight"])
        t["mlp", i] = h, c, x, gu, y, o
        last = i + 1 == self.layers
        return self._step_residual(t, o, c, conv, w["norm.weight" if last else f"layers.{i + 1}.input_layernorm.weight"])

    # ---- backward
    def backward(self, weight: np.ndarray, selector_share: float = 1.0):
        """After forward(): adds the gradients of sum(weight [A, 8] * (unary + selector_share * selector loss)) to self.grad."""
        t, w, g, self.tape = self.tape, self.w, self.grad, None
        weight = np.array(weight, np.float32)
        weight[:, 0] = 0
        args = self._loss_args(t)
        ds = K.loss_bwd(*args, DT.from_numpy(weight.reshape(-1)), selector_share, *(g[x] for x in TABLES))
        h, name = t["h"], SELECTOR + "hidden_projection.weight"
        K.linear_dw(ds, h, g[name])
        dh = K.linear_dx(t.pop("logits"), self.head)
        K.add(K.linear_dx(ds, w[name]), dh)
        dr = DT.zeros(h.shape, "f32")
        self._norm_bwd(t, "norm.weight", dh, dr)
        for i in reversed(range(self.layers)):
            self._norm_bwd(t, f"layers.{i}.post_attention_layernorm.weight", self._mlp_bwd(t, i, dr), dr)
            self._norm_bwd(t, f"layers.{i}.input_layernorm.weight", self._attention_bwd(t, i, dr), dr)

    def _norm_bwd(self, t, name, dh, dr):
        """dh: gradient for the norm of the last residual on the tape; dr: for that residual, which also is the one before."""
        K.norm_bwd(t["res"].pop(), self.w[name], dh, dr, self.grad[name], self.eps)

    def _into_conv(self, conv, h, c, x_grad, dc):
        """-> the gradient for a sublayer's input h, given that for the convolved one, and dc with its other half filled in"""
        w, g, name = self.w, self.grad, conv + "kernel_projection.weight"
        dh = K.conv_bwd(h, c, w[conv + "base_kernel"], 0, x_grad, dc, g[conv + "base_kernel"])
        K.linear_dw(dc, h, g[name])
        K.add(K.linear_dx(dc, w[name]), dh)
        return dh

    def _mlp_bwd(self, t, i, dr):
        w, g, m, conv = self.w, self.grad, f"layers.{i}.mlp.", f"layers.{i}.mlp_conv."
        h, c, x, gu, y, o = t.pop(("mlp", i))
        dc = DT.empty(c.shape, "f32")
        do = K.conv_bwd(o, c, w[conv + "base_kernel"], 1, dr, dc, g[conv + "base_kernel"])
        K.linear_dw(do, y, g[m + "down_proj.weight"])
        dgu = K.silu_mul_bwd(gu, K.linear_dx(do, w[m + "down_proj.weight"]))
        I, dx = y.shape[1], DT.zeros(x.shape, "f32")
        for j, n in enumerate(("gate", "up")):
            part, name = dgu[:, j * I : (j + 1) * I], m + n + "_proj.weight"
            K.linear_dw(part, x, g[name])
            K.add(K.linear_dx(part, w[name]), dx)
        return self._into_conv(conv, h, c, dx, dc)

    def _attention_bwd(self, t, i, dr):
        w, g, a, conv = self.w, self.grad, f"layers.{i}.self_attn.", f"layers.{i}.attention_conv."
        h, c, x, raw, turned, v, vc, y, lse, o = t.pop(("attn", i))
        flat = lambda z: z.view(z.shape[0], -1)
        dc = DT.empty(c.shape, "f32")
        do = K.conv_bwd(o, c, w[conv + "base_kernel"], 1, dr, dc, g[conv + "base_kernel"])
        K.linear_dw(do, flat(y), g[a + "o_proj.weight"])
        dy = K.linear_dx(do, w[a + "o_proj.weight"]).view(y.shape)
        q, k, kc = turned
        dq, dk, dv, dkc, dvc = K.attention_bwd(q, k, v, kc, vc, t["span"], self.window, y, lse, dy)
        dq, dk, dkc = (flat(K.heads_bwd(z, w[a + n + "_norm.weight"], pos, self.inv_freq, d, g[a + n + "_norm.weight"], self.eps))
                       for z, n, pos, d in zip(raw, "qkk", (t["pb"], t["pb"], t["pc"]), (dq, dk, dkc)))
        dx = DT.zeros(x.shape, "f32")
        for n, d, context in (("q", dq, None), ("k", dk, dkc), ("v", flat(dv), flat(dvc))):
            name = a + n + "_proj.weight"
            K.linear_dw(d, x, g[name])
            if context is not None:
                K.linear_dw(context, t["hc"], g[name])
            K.add(K.linear_dx(d, w[name]), dx)
        return self._into_conv(conv, h, c, dx, dc)

    # ---- optimizer
    def grad_norm(self) -> float:
        out = DT.zeros((len(self.names),), "f32")
        for i, k in enumerate(self.names):
            K.square_sum(matrix(self.grad[k]), out, i)
        return float(np.sqrt(out.numpy().astype(np.float64).sum()))

    def update(self, lr: float, table_lr: float, max_norm: float = 1.0, betas=(0.9, 0.99), pull: float = 0.0, decay: float = 0.998,
               scale: float = 1.0) -> float:
        """A step of Adam with the gradients times `scale`, which it clears -> their norm. table_lr: for the selector's tables.
        pull: towards the weights before training, relative to the learning rate. decay: of the moving average."""
        size = self.grad_norm() * scale
        if not np.isfinite(size):
            raise FloatingPointError("the gradients are not finite")
        self.updates += 1
        decay = min(decay, self.updates / (self.updates + 10))
        for k in self.names:
            table = k in TABLES
            K.adam(*(matrix(x[k]) for x in (self.w, self.grad, self.m, self.v, self.start, self.average)), self.updates,
                   table_lr if table else lr, scale * min(1.0, max_norm / (size + 1e-12)), betas, pull, decay, table)
        return size

    def use_average(self):
        """Swap the weights with their moving average (and back)."""
        self.w, self.average = self.average, self.w

    def save(self, path):
        """A checkpoint like the one it began with, with the weights in use."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        arrays = {k: f32_to_bf16(self.w[k].numpy()) if k in self.w else np.array(self.source.get(k)) for k in self.source.keys()}
        head, at = {}, 0
        for k, x in arrays.items():
            head[k] = {"dtype": "BF16", "shape": list(x.shape), "data_offsets": [at, at + x.nbytes]}
            at += x.nbytes
        head = json.dumps(head).encode()
        head += b" " * (-len(head) % 8)
        part = path / "model.safetensors.part"
        with open(part, "wb") as f:
            f.write(struct.pack("<Q", len(head)) + head)
            for x in arrays.values():
                f.write(np.ascontiguousarray(x).tobytes())
        part.replace(path / "model.safetensors")
        shutil.copyfile(self.dir / "config.json", path / "config.json")


def matrix(x: DT) -> DT:
    """As rows of the last dimension."""
    return x.view(-1, x.shape[-1])


def elementwise_f32(x: DT) -> DT:
    """x [N, H] (bf16) as f32"""
    return K.add(x, DT.zeros(x.shape, "f32"))
