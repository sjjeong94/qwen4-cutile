"""Plain numpy (float32) reference of the Qwen4-35B-A3B text model, following HF Qwen4MoeTextModel.

Ground truth for tests, checked against transformers (f32, bench/qwen4_hf_stream.py golden). The
113.6 GB checkpoint is read through memmaps and converted per use: a dense weight when its layer
runs, and only the routed experts that some token picked. Nothing is cached between calls, so a
forward re-reads its weights (fine for the few-token prompts of tests; slow beyond that).

Layout reminders (all checked against the HF code):
- The residual is hc_count = 4 streams of hidden 2048 ("hyper-connections"). Each block reads one
  2048-dim mix of the streams (GatedResidual) and writes its output back into every stream with a
  per-stream weight. No input/post layernorms: the mix's grouped RMSNorm replaces them.
- Layer 1 first adds the PLE term: hashed 2/3-gram embeddings (rows of a 160M x 128 table chosen
  from token ids alone), gated per stream, plus a dilated causal conv.
- Full-attention layers are "Qwen Sparse Attention": an indexer scores mean-pooled groups of 4
  keys; each query attends to the top indexer_budget / 4 complete groups plus its unfinished group.
  Up to 2048 + 3 tokens of context this is plain causal attention.
- GDN as in Qwen3.5 except that the output gate is sigmoid (output_gate_type), not silu.
- MoE: softmax router, top-8 renormalized, plus a sigmoid-gated shared expert.
"""

from dataclasses import dataclass, field

import numpy as np

from qwen4_cutile.model.config import Qwen4Config
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32, f32_to_bf16

PREFIX = "model.language_model."


# ---------------------------------------------------------------- primitives

def q4_dequant(w_bits, group=128, steps=13):
    """bf16 weight bits [N, K] -> float32 after the GPU's int4 round trip (kernels/qwen4.py
    quantize_w4_mse: q = clip(round(w / s), -8, 7), s = group absmax * r / 8 with the clip ratio
    r = 1 - 0.025 j of least squared error; dequantized values rounded to bf16)."""
    w = bf16_to_f32(w_bits)
    g = w.reshape(w.shape[0], -1, group)
    amax = np.maximum(np.abs(g).max(-1, keepdims=True), np.float32(1e-8))
    best_s, best_e = amax / np.float32(8), np.full(amax.shape, np.inf, np.float32)
    for j in range(steps):
        s = amax * (np.float32(1) - np.float32(0.025) * np.float32(j)) / np.float32(8)
        d = g - np.clip(np.floor(g / s + np.float32(0.5)), -8, 7) * s
        e = (d * d).sum(-1, keepdims=True)
        better = e < best_e
        best_s, best_e = np.where(better, s, best_s), np.where(better, e, best_e)
    q = np.clip(np.floor(g / best_s + np.float32(0.5)), -8, 7)
    return bf16_to_f32(f32_to_bf16((q * best_s).reshape(w.shape)))


def rmsnorm(x, w, eps, group=None):
    """Qwen4 RMSNorm: x / rms(x) * (1 + w), the rms taken over groups of `group` features if given."""
    x = x.astype(np.float32)
    shape = x.shape
    if group is not None:
        x = x.reshape(*shape[:-1], -1, group)
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y.reshape(shape) * (1.0 + w)


def silu(x):
    with np.errstate(over="ignore"):
        return x / (1.0 + np.exp(-x))


def sigmoid(x):
    with np.errstate(over="ignore"):  # exp(-x) -> inf gives the right limit, 0
        return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.logaddexp(0.0, x)


def l2norm(x, eps=1e-6):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def rope_cos_sin(positions, rotary_dim, theta, section=None):
    """positions [T], or [T, 3] (t, h, w) with M-RoPE's section: every third frequency from the second on turns by h, from
    the third on by w, up to 3 * section[1] and [2]."""
    inv_freq = 1.0 / (theta ** (np.arange(0, rotary_dim, 2, dtype=np.float32) / rotary_dim))
    positions = np.asarray(positions, np.float32)
    if positions.ndim == 1:
        freqs = positions[:, None] * inv_freq[None, :]
    else:
        freqs = positions[:, :1] * inv_freq
        for axis in 1, 2:
            at = slice(axis, 3 * section[axis], 3)
            freqs[:, at] = positions[:, axis : axis + 1] * inv_freq[at]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb), np.sin(emb)


def apply_rope(x, cos, sin):
    """x [T, H, D]: rotate-half RoPE on the first cos.shape[-1] dims."""
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    rot = np.concatenate([-xr[..., rd // 2:], xr[..., : rd // 2]], axis=-1)
    return np.concatenate([xr * cos[:, None, :] + rot * sin[:, None, :], xp], axis=-1)


def causal_conv(x, prev, w, dilation, act=True):
    """Depthwise causal conv. x [T, C], prev [(K-1)*dilation, C] (oldest first), w [C, K].
    Returns (y [T, C], new prev)."""
    K = w.shape[1]
    T = x.shape[0]
    xin = np.concatenate([prev, x])
    span = (K - 1) * dilation
    y = np.zeros_like(x)
    for j in range(K):
        s = j * dilation
        y += xin[s : s + T] * w[:, j]
    return (silu(y) if act else y), xin[len(xin) - span:].copy()


# ---------------------------------------------------------------- state

@dataclass
class RefState:
    pos: int = 0
    rope: object = None     # RopePositions of a sequence with images
    k: dict = field(default_factory=dict)        # attention layer -> [S, Hkv, D] (roped)
    v: dict = field(default_factory=dict)
    idx_k: dict = field(default_factory=dict)    # attention layer -> [S, Di] raw indexer keys
    conv: dict = field(default_factory=dict)     # GDN layer -> [K-1, C]
    ssm: dict = field(default_factory=dict)      # GDN layer -> [Hv, Dk, Dv]
    ple_ids: dict = field(default_factory=dict)  # PLE layer -> last ngram_size - 1 token ids
    ple_conv: dict = field(default_factory=dict)  # PLE layer -> [(K-1)*dilation, 4H]


# ---------------------------------------------------------------- model

class Qwen4Reference:
    def __init__(self, model_dir, config: Qwen4Config | None = None, expert_int4: bool = False,
                 expert_fn=None):
        """expert_int4: routed experts after the GPU model's int4 round trip (q4_dequant).
        expert_fn: (layer, expert) -> (gate_up, down) float32 weights to use instead (e.g. the GPU
        model's own int4 experts, ExpertStore.dequantize)."""
        self.cfg = config or Qwen4Config.from_model_dir(model_dir)
        self.expert_int4 = expert_int4
        self.expert_fn = expert_fn
        self.force_routes = None   # {layer: [T, top_k]}: use these experts instead of the top k
        self.st = SafetensorsDir(model_dir)
        self.routes = []  # per forward: {layer: [T, top_k] expert ids}

    def w(self, name):
        return self.st.get_f32(PREFIX + name)

    def raw(self, name):
        return self.st.get(PREFIX + name)

    # -- hyper-connections -------------------------------------------------

    def hc_mix(self, p, x, combine=True):
        """GatedResidual: x [T, 4H] -> (block input [T, H], per-stream injection weights [T, 4])."""
        c = self.cfg
        H, n = c.hidden_size, c.hc_count
        hn = rmsnorm(x, self.w(p + "hc_norm.weight"), c.rms_norm_eps, group=H)
        m = silu(hn @ self.w(p + "input_mix_weight_down.weight").T / n)
        m = sigmoid(m @ self.w(p + "input_mix_weight_up.weight").T)
        mixed = (m * hn).reshape(-1, n, H).mean(axis=1)
        if not combine:
            return mixed, None
        inj = 2.0 * sigmoid(hn @ self.w(p + "block_inject_weight.weight").T / n)
        return mixed, inj

    @staticmethod
    def inject(x, y, inj):
        T, H = y.shape
        return x + (y[:, None, :] * inj[:, :, None]).reshape(T, -1)

    # -- PLE (hashed n-gram embedding) ---------------------------------------

    def ngram_ids(self, i, tokens, st: RefState):
        """Row ids [T, heads] into the concatenated n-gram table for `tokens`, continuing st."""
        c = self.cfg
        p = f"layers.{i}.ple.ple_embedding."
        mult = self.raw(p + "layer_multipliers").astype(np.int64)
        sizes = self.raw(p + "ngram_heads_vocab_sizes").astype(np.int64)
        offs = self.raw(p + "ngram_heads_offsets").astype(np.int64)
        ctx = c.ngram_size - 1
        eos = c.eos_token_id
        prev = st.ple_ids.get(i, np.full(ctx, eos, np.int64))
        hist = np.concatenate([prev, np.asarray(tokens, np.int64)])
        st.ple_ids[i] = hist[-ctx:].copy()
        L = len(hist)
        pos = np.arange(L)
        eos_pos = np.where(hist == eos, pos, -1)
        prev_eos = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])
        in_seg = pos - (prev_eos + 1)
        shifted = []
        for s in range(c.ngram_size):
            src = pos - s
            g = hist[np.maximum(src, 0)]
            shifted.append(np.where((in_seg >= s) & (src >= 0), g, eos))
        blocks = []
        with np.errstate(over="ignore"):
            for n in range(2, c.ngram_size + 1):
                a = (n - 2) * c.heads_per_ngram
                mixed = shifted[0] * mult[0]
                for q in range(1, n):
                    mixed = np.bitwise_xor(mixed, shifted[q] * mult[q])
                ids = np.remainder(mixed[:, None], sizes[None, a : a + c.heads_per_ngram])
                blocks.append(ids + offs[None, a : a + c.heads_per_ngram])
        return np.concatenate(blocks, axis=1)[ctx:]

    def ngram_embed(self, i, ids):
        """ids [T, heads] -> [T, heads * 128] f32, gathered from the shards."""
        c = self.cfg
        p = f"layers.{i}.ple.ple_embedding.ngram_embedding.shard_"
        first = self.raw(p + "0.weight")
        rows = first.shape[0]
        flat = ids.reshape(-1)
        out = np.empty((flat.size, first.shape[1]), np.uint16)
        shard, row = np.divmod(flat, rows)
        for s in np.unique(shard):
            m = shard == s
            out[m] = self.raw(f"{p}{s}.weight")[row[m]]
        return bf16_to_f32(out).reshape(ids.shape[0], -1)

    def ple(self, i, x, tokens, st: RefState):
        c = self.cfg
        H, n = c.hidden_size, c.hc_count
        p = f"layers.{i}.ple."
        emb = self.ngram_embed(i, self.ngram_ids(i, tokens, st))
        key = rmsnorm(emb @ self.w(p + "key_proj.weight").T, self.w(p + "norm_key.weight"),
                      c.rms_norm_eps, group=H).reshape(-1, n, H)
        value = emb @ self.w(p + "value_proj.weight").T
        query = rmsnorm(x, self.w(p + "norm_query.weight"), c.rms_norm_eps, group=H).reshape(-1, n, H)
        gate = (key * query).sum(-1, keepdims=True) / np.sqrt(H)
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gv = (sigmoid(gate) * value[:, None, :]).reshape(-1, n * H)
        gvn = rmsnorm(gv, self.w(p + "norm_conv.weight"), c.rms_norm_eps, group=H)
        K, dil = c.ple_conv_kernel_size, c.ngram_size
        prev = st.ple_conv.get(i, np.zeros(((K - 1) * dil, n * H), np.float32))
        conv, st.ple_conv[i] = causal_conv(gvn, prev, self.w(p + "conv1d.weight")[:, 0, :], dil)
        return gv + conv

    # -- token mixers ------------------------------------------------------

    def rope(self, seq, st: RefState):
        """cos, sin of the rotary positions at these places in the sequence."""
        c = self.cfg
        return rope_cos_sin(seq if st.rope is None else st.rope.at(seq), c.rotary_dim, c.rope_theta, c.mrope_section)

    def attention(self, i, x, st: RefState):
        c = self.cfg
        T = x.shape[0]
        H, Hkv, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        p = f"layers.{i}.self_attn."
        qg = (x @ self.w(p + "q_proj.weight").T).reshape(T, H, 2 * D)
        q, gate = qg[..., :D], qg[..., D:].reshape(T, H * D)
        k = (x @ self.w(p + "k_proj.weight").T).reshape(T, Hkv, D)
        v = (x @ self.w(p + "v_proj.weight").T).reshape(T, Hkv, D)
        q = rmsnorm(q, self.w(p + "q_norm.weight"), c.rms_norm_eps)
        k = rmsnorm(k, self.w(p + "k_norm.weight"), c.rms_norm_eps)
        positions = np.arange(st.pos, st.pos + T)
        cos, sin = self.rope(positions, st)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k_all = np.concatenate([st.k[i], k]) if i in st.k else k
        v_all = np.concatenate([st.v[i], v]) if i in st.v else v
        st.k[i], st.v[i] = k_all, v_all

        sel = self.select(i, x, positions, cos, sin, st)  # [T, S] bool
        rep = H // Hkv
        kk = np.repeat(k_all, rep, axis=1).transpose(1, 0, 2)
        vv = np.repeat(v_all, rep, axis=1).transpose(1, 0, 2)
        s = q.transpose(1, 0, 2) @ kk.transpose(0, 2, 1) / np.sqrt(D)  # [H, T, S]
        s = np.where(sel[None], s, -np.inf)
        s -= s.max(-1, keepdims=True)
        pr = np.exp(s)
        pr /= pr.sum(-1, keepdims=True)
        o = (pr @ vv).transpose(1, 0, 2).reshape(T, H * D)
        return (o * sigmoid(gate)) @ self.w(p + "o_proj.weight").T

    def select(self, i, x, positions, cos, sin, st: RefState):
        """Indexer: which keys each query attends to. [T, S] bool over all keys so far."""
        c = self.cfg
        T = x.shape[0]
        Hi, Di, G = c.indexer_n_heads, c.indexer_head_dim, c.indexer_group
        p = f"layers.{i}.self_attn.indexer."
        qk = x @ self.w(p + "index_qk_proj.weight").T
        q = rmsnorm(qk[:, : Hi * Di].reshape(T, Hi, Di), self.w(p + "q_layernorm.weight"), c.rms_norm_eps)
        q = apply_rope(q, cos, sin)
        kraw = np.concatenate([st.idx_k[i], qk[:, Hi * Di:]]) if i in st.idx_k else qk[:, Hi * Di:]
        st.idx_k[i] = kraw
        S = kraw.shape[0]
        ngroups = S // G
        sel = np.zeros((T, S), bool)
        budget = c.indexer_budget // G
        if ngroups:
            kg = rmsnorm(kraw[: ngroups * G].reshape(ngroups, G, Di).mean(1), self.w(p + "k_layernorm.weight"),
                         c.rms_norm_eps)
            gc, gs = self.rope(np.arange(ngroups) * G, st)  # group-start positions
            kg = apply_rope(kg[:, None, :], gc, gs)[:, 0, :]
            scores = np.maximum(np.einsum("thd,gd->thg", q, kg), 0).sum(1) / np.sqrt(Di)  # [T, ngroups]
        for t, pos in enumerate(positions):
            complete = (pos + 1) // G
            if complete:
                cand = np.arange(complete)
                if complete > budget:
                    sc = scores[t, :complete]
                    cand = np.argsort(-sc, kind="stable")[:budget]
                sel[t, (cand[:, None] * G + np.arange(G)).reshape(-1)] = True
            sel[t, complete * G : pos + 1] = True
        return sel

    def gdn(self, i, x, st: RefState):
        c = self.cfg
        T = x.shape[0]
        Hk, Hv, Dk, Dv = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, \
            c.linear_value_head_dim
        K = c.linear_conv_kernel_dim
        p = f"layers.{i}.linear_attn."
        qkv = x @ self.w(p + "in_proj_qkv.weight").T
        z = (x @ self.w(p + "in_proj_z.weight").T).reshape(T, Hv, Dv)
        b = x @ self.w(p + "in_proj_b.weight").T
        a = x @ self.w(p + "in_proj_a.weight").T
        prev = st.conv.get(i, np.zeros((K - 1, qkv.shape[1]), np.float32))
        qkv, st.conv[i] = causal_conv(qkv, prev, self.w(p + "conv1d.weight")[:, 0, :], 1)
        kd = Hk * Dk
        q = l2norm(qkv[:, :kd].reshape(T, Hk, Dk)) / np.sqrt(Dk)
        k = l2norm(qkv[:, kd : 2 * kd].reshape(T, Hk, Dk))
        v = qkv[:, 2 * kd:].reshape(T, Hv, Dv)
        q, k = np.repeat(q, Hv // Hk, axis=1), np.repeat(k, Hv // Hk, axis=1)
        beta = sigmoid(b)
        g = -np.exp(self.w(p + "A_log")) * softplus(a + self.w(p + "dt_bias"))
        S = st.ssm.get(i, np.zeros((Hv, Dk, Dv), np.float32))
        o = np.empty((T, Hv, Dv), np.float32)
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            delta = (v[t] - np.einsum("hkv,hk->hv", S, k[t])) * beta[t][:, None]
            S = S + k[t][:, :, None] * delta[:, None, :]
            o[t] = np.einsum("hkv,hk->hv", S, q[t])
        st.ssm[i] = S
        on = o / np.sqrt(np.mean(o * o, -1, keepdims=True) + c.rms_norm_eps) * self.w(p + "norm.weight")
        return (on * sigmoid(z)).reshape(T, Hv * Dv) @ self.w(p + "out_proj.weight").T

    def moe(self, i, x, routes):
        c = self.cfg
        p = f"layers.{i}.mlp."
        logits = x @ self.w(p + "gate.weight").T
        pr = np.exp(logits - logits.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        top = np.argsort(-pr, axis=-1, kind="stable")[:, : c.num_experts_per_tok]
        if self.force_routes is not None and i in self.force_routes:   # e.g. another model's choice
            top = self.force_routes[i]
        tw = np.take_along_axis(pr, top, -1)
        tw /= tw.sum(-1, keepdims=True)
        routes[i] = top
        out = np.zeros_like(x)
        gu_all, dn_all = self.raw(p + "experts.gate_up_proj"), self.raw(p + "experts.down_proj")
        I = c.moe_intermediate_size
        ew = q4_dequant if self.expert_int4 else bf16_to_f32
        for e in np.unique(top):
            rows, slot = np.nonzero(top == e)
            wgu, wdn = self.expert_fn(i, e) if self.expert_fn else (ew(gu_all[e]), ew(dn_all[e]))
            gu = x[rows] @ wgu.T
            y = (silu(gu[:, :I]) * gu[:, I:]) @ wdn.T
            np.add.at(out, rows, y * tw[rows, slot][:, None])
        sh = p + "shared_expert."
        ys = (silu(x @ self.w(sh + "gate_proj.weight").T) * (x @ self.w(sh + "up_proj.weight").T)) \
            @ self.w(sh + "down_proj.weight").T
        return out + sigmoid(x @ self.w(p + "shared_expert_gate.weight").T) * ys

    # -- full forward ------------------------------------------------------

    def forward(self, tokens, st: RefState, return_hidden=False):
        """Process `tokens` (continuing from st.pos). Returns logits [T, vocab] (f32)."""
        c = self.cfg
        tokens = np.asarray(tokens, np.int64)
        e = bf16_to_f32(self.raw("embed_tokens.weight")[tokens])
        x = np.tile(e, (1, c.hc_count))  # [T, 4H]
        routes = {}
        for i, kind in enumerate(c.layer_types):
            p = f"layers.{i}."
            if i + 1 in c.ple_layer_ids:
                x = x + self.ple(i, x, tokens, st)
            h, inj = self.hc_mix(p + "attn_hyper_connection.", x)
            y = self.attention(i, h, st) if kind == "full_attention" else self.gdn(i, h, st)
            x = self.inject(x, y, inj)
            h, inj = self.hc_mix(p + "mlp_hyper_connection.", x)
            x = self.inject(x, self.moe(i, h, routes), inj)
        st.pos += len(tokens)
        self.routes.append(routes)
        h, _ = self.hc_mix("hyper_connection_mixer.", x, combine=False)
        logits = self.lm_head(h)
        return (logits, h) if return_hidden else logits

    def lm_head(self, h, chunk=32768):
        head = self.st.get("lm_head.weight")
        return np.concatenate([h @ bf16_to_f32(head[s : s + chunk]).T for s in range(0, head.shape[0], chunk)],
                              axis=1)
