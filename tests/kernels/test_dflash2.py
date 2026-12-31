"""The DFlash2 draft model on the GPU against numpy (after SGLang's dflash.py), with a small random checkpoint."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from qwen4_cutile.kernels import dflash2 as K
from qwen4_cutile.model import dflash2
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.safetensors_io import bf16_to_f32, f32_to_bf16
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

H, HEADS, D, I, V, LAYERS, WIN, TAPS, RANK = 1024, 8, 128, 2048, 4992, 2, 256, (3, 5), 256
MASK = V - 1


def checkpoint(path: Path, rng) -> dict:
    """Writes a random one. -> its tensors as f32. (As in a trained model a layer adds little to its input: else the layers
    would enlarge the differences in rounding.)"""
    n = lambda *shape: rng.standard_normal(shape) / np.sqrt(shape[-1])
    w = {"fc.weight": n(H, len(TAPS) * H), "hidden_norm.weight": 1 + 0.1 * n(H) * np.sqrt(H), "norm.weight": np.ones(H),
         "candidate_selector.hidden_projection.weight": n(RANK, H),
         "candidate_selector.predecessor_codebook": n(V, RANK) * 8, "candidate_selector.successor_codebook": n(V, RANK) * 8}
    for i in range(LAYERS):
        p = f"layers.{i}."
        w |= {p + "input_layernorm.weight": 1 + rng.standard_normal(H) / 10, p + "post_attention_layernorm.weight": np.ones(H),
              p + "self_attn.q_proj.weight": n(HEADS * D, H), p + "self_attn.k_proj.weight": n(2 * D, H),
              p + "self_attn.v_proj.weight": n(2 * D, H), p + "self_attn.o_proj.weight": n(H, HEADS * D) / 3,
              p + "self_attn.q_norm.weight": 1.5 + rng.standard_normal(D) / 10,
              p + "self_attn.k_norm.weight": 1.5 + rng.standard_normal(D) / 10,
              p + "mlp.gate_proj.weight": n(I, H), p + "mlp.up_proj.weight": n(I, H), p + "mlp.down_proj.weight": n(H, I) / 3}
        for c in ("attention_conv.", "mlp_conv."):
            w |= {p + c + "base_kernel": np.array([1, 0.3])[:, None] + rng.standard_normal((2, 2, H)) / 5, p + c + "kernel_projection.weight": n(H // 4, H)}
    w = {k: f32_to_bf16(x.astype(np.float32)) for k, x in w.items()}
    head, at = {}, 0
    for k, x in w.items():
        head[k] = {"dtype": "BF16", "shape": x.shape, "data_offsets": [at, at + x.nbytes]}
        at += x.nbytes
    head = json.dumps(head).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"".join(x.tobytes() for x in w.values()))
    (path / "config.json").write_text(json.dumps({
        "architectures": ["DFlash2DraftModel"], "hidden_size": H, "head_dim": D, "rms_norm_eps": 1e-6, "is_causal": True,
        "num_attention_heads": HEADS, "num_key_value_heads": 2, "sliding_window": WIN, "block_size": 8,
        "num_hidden_layers": LAYERS, "rope_theta": 1e7, "dflash_config": {
            "target_layer_ids": [k - 1 for k in TAPS], "conv_kernel_size": 2, "attention_mode": "gqa", "output_multiplier": 1.0,
            "final_logit_softcapping": None, "selector_top_k": 16, "mask_token_id": MASK}}))
    return {k: bf16_to_f32(x) for k, x in w.items()}


def bf16(x):
    return bf16_to_f32(f32_to_bf16(np.asarray(x, np.float32))).astype(np.float64)


class Reference:
    """In float64, but rounded to bf16 where the kernels store their results."""

    def __init__(self, w, embed, head):
        self.w, self.embed, self.head = w, embed, head
        self.invf = 1e7 ** (-np.arange(0, D, 2) / D)

    @staticmethod
    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-6) * w

    def rope(self, x, pos):         # [T, heads, D]
        a = (np.asarray(pos)[:, None] * self.invf)[:, None]
        p, q = x[..., : D // 2], x[..., D // 2 :]
        return np.concatenate([p * np.cos(a) - q * np.sin(a), q * np.cos(a) + p * np.sin(a)], -1)

    def conv(self, x, c, name, side):
        """x [L, H]: one block."""
        c, base = np.repeat(c.reshape(-1, 2, 2, H // 16)[:, side], 16, -1), self.w[name + "base_kernel"][side]
        before = np.concatenate([np.zeros((1, H)), x[:-1]])
        return (base[0] + c[:, 0]) * x + (base[1] + c[:, 1]) * before

    def drafts(self, hidden, first, pos, token, most):
        """hidden [positions, taps * H], known from `first` on; the last token is at pos."""
        w, L = self.w, 1 + most
        at, own = np.arange(first, pos), np.arange(pos, pos + L)
        context = bf16(self.rms(hidden[first:pos] @ w["fc.weight"].T, w["hidden_norm.weight"]))
        x = self.embed[[token] + [MASK] * most].astype(np.float64)
        for i in range(LAYERS):
            p, a = f"layers.{i}.", f"layers.{i}.self_attn."
            keys = lambda y, ps: bf16(self.rope(self.rms(bf16(y @ w[a + "k_proj.weight"].T).reshape(-1, 2, D), w[a + "k_norm.weight"]),
                                                ps))
            values = lambda y: bf16(y @ w[a + "v_proj.weight"].T).reshape(-1, 2, D)
            h = bf16(self.rms(x, w[p + "input_layernorm.weight"]))
            c = bf16(h @ w[p + "attention_conv.kernel_projection.weight"].T)
            y = bf16(self.conv(h, c, p + "attention_conv.", 0))
            q = bf16(self.rope(self.rms(bf16(y @ w[a + "q_proj.weight"].T).reshape(L, HEADS, D), w[a + "q_norm.weight"]), own))
            k = np.repeat(np.concatenate([keys(context, at), keys(y, own)]), HEADS // 2, 1)
            v = np.repeat(np.concatenate([values(context), values(y)]), HEADS // 2, 1)
            s = np.einsum("qhd,khd->hqk", q, k) / D ** 0.5
            there = np.concatenate([at, own])[None]
            s = np.where((there <= own[:, None]) & (there > own[:, None] - WIN), s, -np.inf)
            s = np.exp(s - s.max(-1, keepdims=True))
            o = bf16(np.einsum("hqk,khd->qhd", s / s.sum(-1, keepdims=True), v)).reshape(L, -1) @ w[a + "o_proj.weight"].T
            x = bf16(x + self.conv(bf16(o), c, p + "attention_conv.", 1))
            h = bf16(self.rms(x, w[p + "post_attention_layernorm.weight"]))
            c = bf16(h @ w[p + "mlp_conv.kernel_projection.weight"].T)
            y = bf16(self.conv(h, c, p + "mlp_conv.", 0))
            g, u = bf16(y @ w[p + "mlp.gate_proj.weight"].T), bf16(y @ w[p + "mlp.up_proj.weight"].T)
            y = bf16(bf16(g / (1 + np.exp(-g)) * u) @ w[p + "mlp.down_proj.weight"].T)
            x = bf16(x + self.conv(y, c, p + "mlp_conv.", 1))
        h = bf16(self.rms(x, w["norm.weight"]))[1:]
        s, toks, probs = "candidate_selector.", [], []
        weights = h @ w[s + "hidden_projection.weight"].T
        for y, by in zip(h, weights):
            logits = self.head @ y
            top = np.argsort(-logits)[:16]
            z = logits[top] + w[s + "successor_codebook"][top] @ (w[s + "predecessor_codebook"][token] *
                                                                 by)
            z = np.exp(z - z.max())
            token = int(top[z.argmax()])
            toks.append(token)
            probs.append(z.max() / z.sum())
        return toks, probs, weights


class DFlash2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dev.init()
        rng = cls.rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as d:
            w = checkpoint(Path(d), rng)
            embed, head = (f32_to_bf16(rng.standard_normal((V, H)).astype(np.float32) * s) for s in (1, 0.2))
            with mock.patch.object(dflash2.QWeight, "quantize", lambda w: w):
                cls.m = dflash2.DFlash2(d, embed, H)
        cls.head = DT.from_numpy(head, "bf16")
        cls.ref = Reference(w, bf16_to_f32(embed), bf16_to_f32(head))
        cls.hidden = bf16_to_f32(f32_to_bf16(rng.standard_normal((4, 700, len(TAPS) * H)).astype(np.float32)))

    def feed(self, slot, start, end, drop=0):
        """The step that computes positions start to end of the request in this slot, all but the last `drop` kept."""
        x = np.zeros((-(-(end - start) // 16) * 16, len(TAPS) * H), np.float32)
        x[: end - start] = self.hidden[slot, start:end]
        context = self.m.new_context(len(x))
        for i, layer in enumerate(TAPS):
            self.m.add_context(layer, DT.from_numpy(x[:, i * H : (i + 1) * H], "bf16"), context)
        keep = range(max(0, end - start - drop - WIN), end - start - drop)
        self.m.store(context, list(keep), [start + r for r in keep], [slot] * len(keep))

    def check(self, requests, most):
        started = self.m.start(requests, most, self.head)
        weights = started[1].numpy()[: len(requests) * (1 + most)].reshape(len(requests), 1 + most, RANK)[:, 1:]
        for (slot, first, pos, token), (toks, probs), x in zip(requests, self.m.finish(started), weights, strict=True):
            want, p, y = self.ref.drafts(self.hidden[slot], first, pos, token, most)
            self.assertEqual(toks, want)
            self.assertLess(np.linalg.norm(x - y) / np.linalg.norm(y), 0.02)
            np.testing.assert_allclose(probs, p, atol=0.1)      # (they turn 1% of a logit of 20 into 0.05)

    def test_drafts(self):
        """One to 8 requests: short contexts, none, beyond the window, and with a gap; the graph gives the same."""
        for slot, steps in ((0, [(0, 90), (90, 91), (91, 99)]), (1, [(0, 600), (600, 640)]), (3, [(300, 330)])):
            for start, end in steps:
                self.feed(slot, start, end)
        self.feed(0, 99, 107, drop=5)       # rejected drafts, whose places the right tokens take
        self.feed(0, 102, 103)
        a, b, none, gap = (0, 0, 103, 17), (1, 0, 640, 5), (2, 40, 40, 9), (3, 300, 330, 11)
        for _ in range(2):
            self.check([a], 7)
            self.check([b], 7)
            self.check([none], 3)
            self.check([gap, b], 5)
            self.check([a, b, gap], 4)
            self.check([a, b, none, gap, b, a, gap, a], 1)
            self.m.capture()

    def test_top(self):
        x = self.rng.standard_normal((16, 70000)).astype(np.float32)
        x[3, 4096:4120] = 9         # ties
        x[4, 69990:] = np.arange(10) + 10
        v, i = (t.numpy()[:5] for t in K.top(DT.from_numpy(x), 5))
        want = np.argsort(-x[:5], kind="stable")[:, :16]
        np.testing.assert_array_equal(i, want)
        np.testing.assert_array_equal(v, np.take_along_axis(x[:5], want, 1))


if __name__ == "__main__":
    unittest.main()
