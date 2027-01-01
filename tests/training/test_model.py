"""The draft model's training pass on the GPU against numpy in float64: losses, and gradients by finite differences."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32, f32_to_bf16
from qwen4_cutile.training import kernels as K
from qwen4_cutile.training import model as M

H, HEADS, D, I, V, LAYERS, WIN, RANK, EPS = 512, 8, 128, 512, 1500, 2, 128, 256, 1e-6
HEAD_IDS = np.sort(np.random.default_rng(5).permutation(V)[:1024])


def checkpoint(path: Path, rng):
    n = lambda *shape: rng.standard_normal(shape) / np.sqrt(shape[-1])
    s = "candidate_selector."
    w = {"fc.weight": n(H, 2 * H), "hidden_norm.weight": 1 + 0.1 * rng.standard_normal(H), "norm.weight": 1 + rng.standard_normal(H) / 10,
         s + "hidden_projection.weight": n(RANK, H), s + "predecessor_codebook": n(V, RANK) * 8, s + "successor_codebook": n(V, RANK) * 8}
    for i in range(LAYERS):
        p = f"layers.{i}."
        w |= {p + "input_layernorm.weight": 1 + rng.standard_normal(H) / 10, p + "post_attention_layernorm.weight": 1 + rng.standard_normal(H) / 10,
              p + "self_attn.q_proj.weight": n(HEADS * D, H), p + "self_attn.k_proj.weight": n(2 * D, H),
              p + "self_attn.v_proj.weight": n(2 * D, H), p + "self_attn.o_proj.weight": n(H, HEADS * D),
              p + "self_attn.q_norm.weight": 1.5 + rng.standard_normal(D) / 10, p + "self_attn.k_norm.weight": 1.5 + rng.standard_normal(D) / 10,
              p + "mlp.gate_proj.weight": n(I, H), p + "mlp.up_proj.weight": n(I, H), p + "mlp.down_proj.weight": n(H, I)}
        for c in ("attention_conv.", "mlp_conv."):
            w |= {p + c + "base_kernel": np.array([1, 0.3])[:, None] + rng.standard_normal((2, 2, H)) / 5,
                  p + c + "kernel_projection.weight": n(H // 4, H) / 3}
    w = {k: f32_to_bf16(x.astype(np.float32)) for k, x in w.items()}
    head, at = {}, 0
    for k, x in w.items():
        head[k] = {"dtype": "BF16", "shape": x.shape, "data_offsets": [at, at + x.nbytes]}
        at += x.nbytes
    head = json.dumps(head).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"".join(x.tobytes() for x in w.values()))
    (path / "config.json").write_text(json.dumps({
        "hidden_size": H, "head_dim": D, "rms_norm_eps": EPS, "num_hidden_layers": LAYERS, "sliding_window": WIN, "rope_theta": 1e7,
        "dflash_config": {"mask_token_id": V - 1}}))


class Reference:
    """One block at a time, written from the definition rather than from the kernels."""

    def __init__(self, embed, head, batch, candidates):
        self.embed, self.head, self.b, self.candidates = embed, head, batch, candidates
        self.context = bf16_to_f32(batch.context).astype(np.float64)
        self.invf = 1e7 ** (-np.arange(0, D, 2) / D)

    @staticmethod
    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w

    def rope(self, x, pos):
        a = (np.asarray(pos)[:, None] * self.invf)[:, None]
        p, q = x[..., : D // 2], x[..., D // 2 :]
        return np.concatenate([p * np.cos(a) - q * np.sin(a), q * np.cos(a) + p * np.sin(a)], -1)

    def conv(self, x, c, base, side):
        c = np.repeat(c.reshape(-1, 2, 2, H // 16)[:, side], 16, -1)
        before = np.concatenate([np.zeros((1, H)), x[:-1]])
        return (base[side, 0] + c[:, 0]) * x + (base[side, 1] + c[:, 1]) * before

    def loss(self, w, weight, share):
        """-> (loss, unary [A, 8], selector [A, 8])"""
        b, unary, selector = self.b, np.zeros((len(self.b.spans), 8)), np.zeros((len(self.b.spans), 8))
        for n, ((lo, hi), pos) in enumerate(zip(b.spans, b.starts)):
            own = pos + np.arange(8)
            context, at = self.rms(self.context[lo:hi], w["hidden_norm.weight"]), b.positions[lo:hi]
            x = self.embed[[b.tokens[n, 0]] + [V - 1] * 7]
            for i in range(LAYERS):
                p, a = f"layers.{i}.", f"layers.{i}.self_attn."
                keys = lambda y, ps: self.rope(self.rms((y @ w[a + "k_proj.weight"].T).reshape(-1, 2, D), w[a + "k_norm.weight"]), ps)
                h = self.rms(x, w[p + "input_layernorm.weight"])
                c, base = h @ w[p + "attention_conv.kernel_projection.weight"].T, w[p + "attention_conv.base_kernel"]
                y = self.conv(h, c, base, 0)
                q = self.rope(self.rms((y @ w[a + "q_proj.weight"].T).reshape(8, HEADS, D), w[a + "q_norm.weight"]), own)
                k = np.repeat(np.concatenate([keys(context, at), keys(y, own)]), HEADS // 2, 1)
                v = np.repeat((np.concatenate([context, y]) @ w[a + "v_proj.weight"].T).reshape(-1, 2, D), HEADS // 2, 1)
                s = np.einsum("qhd,khd->hqk", q, k) / D ** 0.5
                there = np.concatenate([at, own])[None]
                s = np.where((there <= own[:, None]) & (there > own[:, None] - WIN), s, -np.inf)
                s = np.exp(s - s.max(-1, keepdims=True))
                o = np.einsum("hqk,khd->qhd", s / s.sum(-1, keepdims=True), v).reshape(8, -1) @ w[a + "o_proj.weight"].T
                x = x + self.conv(o, c, base, 1)
                h = self.rms(x, w[p + "post_attention_layernorm.weight"])
                c, base = h @ w[p + "mlp_conv.kernel_projection.weight"].T, w[p + "mlp_conv.base_kernel"]
                y = self.conv(h, c, base, 0)
                g = y @ w[p + "mlp.gate_proj.weight"].T
                y = (g / (1 + np.exp(-g)) * (y @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
                x = x + self.conv(y, c, base, 1)
            h = self.rms(x, w["norm.weight"])
            logits, s = h @ self.head.T, h @ w["candidate_selector.hidden_projection.weight"].T
            lp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
            for j in range(1, 8):
                teacher = {HEAD_IDS.tolist().index(t): q for t, q in zip(b.top_ids[n, j], b.top_p[n, j]) if q > 0 and t in HEAD_IDS}
                unary[n, j] = -sum(q * lp[j, c] for c, q in teacher.items())
                cand = self.candidates[n, j]
                z = logits[j, cand] + w["candidate_selector.successor_codebook"][HEAD_IDS[cand]] @ (
                    w["candidate_selector.predecessor_codebook"][b.tokens[n, j - 1]] * s[j])
                z = z - np.logaddexp.reduce(z)
                selector[n, j] = -sum(teacher.get(c, 0) * q for c, q in zip(cand, z))
        return float((weight[:, 1:] * (unary + share * selector)[:, 1:]).sum()), unary, selector


def batch(rng) -> M.Batch:
    """Two samples with contexts of 150 and 60 rows from position 1,000 and 7; blocks with a long, a short and no context."""
    spans = np.array([[0, 150], [0, 70], [20, 149], [150, 210], [150, 151], [150, 150], [150, 180], [0, 128]])
    positions = np.zeros(256, int)
    positions[:150], positions[150:210] = 1000 + np.arange(150), 7 + np.arange(60)
    starts = np.array([(1000 if lo < 150 else 7 - 150) + hi for lo, hi in spans])
    p = rng.dirichlet(np.ones(20) * 0.3, (8, 8)) * (rng.random((8, 8, 20)) < 0.8)
    p[2, 5:] = 0        # the end of a text
    ids = np.stack([rng.permutation(V)[:20] for _ in range(64)]).reshape(8, 8, 20)
    return M.Batch(f32_to_bf16(rng.standard_normal((256, H)).astype(np.float32)), positions, spans, starts,
                   rng.integers(V, size=(8, 8)), ids, p.astype(np.float32))


class ModelTest(unittest.TestCase):
    SHARE = 0.7

    @classmethod
    def setUpClass(cls):
        dev.init()
        rng = cls.rng = np.random.default_rng(0)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name)
        checkpoint(cls.path, rng)
        embed, head = (f32_to_bf16(rng.standard_normal((V, H)).astype(np.float32) * s) for s in (1, 0.15))
        cls.m = M.Model(cls.path, embed, head[HEAD_IDS], HEAD_IDS)
        cls.b = batch(rng)
        cls.weight = rng.random((8, 8)).astype(np.float32)
        cls.weight[cls.b.top_p.sum(-1) == 0] = 0
        cls.stats = cls.m.forward(cls.b)
        cls.candidates = cls.m.tape["ci"].numpy().reshape(8, 8, 16)
        cls.m.backward(cls.weight, cls.SHARE)
        cls.grad = {k: g.numpy().astype(np.float64) for k, g in cls.m.grad.items()}
        st = SafetensorsDir(cls.path)
        cls.w = {k: st.get_f32(k).astype(np.float64) for k in st.keys()}
        cls.ref = Reference(bf16_to_f32(embed).astype(np.float64), bf16_to_f32(head[HEAD_IDS]).astype(np.float64), cls.b, cls.candidates)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_loss(self):
        _, unary, selector = self.ref.loss(self.w, self.weight, self.SHARE)
        for j, want in enumerate((unary, selector)):
            np.testing.assert_allclose(self.stats[:, 1:, j], want[:, 1:], atol=0.1)

    def slope(self, k, direction):
        """Of the reference's loss along the direction in weight k."""
        e = 1e-5 / np.abs(direction).max()
        up, down = (self.ref.loss({**self.w, k: self.w[k] + s * e * direction}, self.weight, self.SHARE)[0] for s in (1, -1))
        return (up - down) / (2 * e)

    def test_gradients(self):
        """Along the gradient itself (whose slope is its norm), and along random directions, of every weight."""
        for k, g in self.grad.items():
            size = np.linalg.norm(g)
            with self.subTest(k):
                self.assertGreater(size, 0)
                self.assertAlmostEqual(self.slope(k, g / size) / size, 1, delta=0.03)
                for _ in range(2):      # a random half of the elements, with the signs of the gradient: errors do not cancel
                    d = np.sign(g) * (self.rng.random(g.shape) < 0.5)
                    self.assertAlmostEqual(self.slope(k, d) / (g * d).sum(), 1, delta=0.03)

    def test_frozen(self):
        self.assertNotIn("fc.weight", self.grad)
        self.assertNotIn("hidden_norm.weight", self.grad)


if __name__ == "__main__":
    unittest.main()
