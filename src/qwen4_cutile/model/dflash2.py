"""DFlash2 draft model: 5 dense layers that propose up to 7 tokens after the last one in one pass.

RadixArk/Qwen4-35B-A3B-Dflash2, after SGLang's srt/models/dflash.py. A block is the last token, whose successor is not known
yet, and a mask token for each one to propose. Its layers attend to the block and to a context, one entry for each of the
2,048 tokens before the block, made of the main model's hidden states: what goes into the attention of layers 20, 24, 28,
32 and 36, projected and added up during the main model's step (Qwen4Model._body).

The main model's LM head turns the output into 16 candidates per token. Which of them are proposed depends also on the token
before: a table of 256 numbers for each token as predecessor and one as successor, weighted by the output, scores each pair.
"""

import json
import logging
import time
from pathlib import Path

import numpy as np

from qwen4_cutile.kernels import dflash2 as K
from qwen4_cutile.kernels import elementwise, norm
from qwen4_cutile.kernels.common import pad16
from qwen4_cutile.kernels.gemm import QWeight, matmul, matmul_silu_mul
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32
from qwen4_cutile.runtime.tensor import Arena, DeviceTensor as DT, Workspace

log = logging.getLogger(__name__)


def padded(x, dtype=np.int32) -> DT:
    a = np.zeros(pad16(len(x)), dtype)
    a[: len(x)] = x
    return DT.from_numpy(a, sync=False)


class DFlash2:
    CONTEXTS = K.REQUESTS       # requests with a context at the same time
    ARENA = 4 * 2**20           # temporaries of a pass

    def __init__(self, model_dir, embed: np.ndarray, hidden_size: int, contexts: int = CONTEXTS):
        """embed: the main model's embedding table (bf16 bits, on the host)."""
        t, path = time.perf_counter(), Path(model_dir)
        if not (path / "config.json").exists():
            raise FileNotFoundError(f"no DFlash2 model in {path}: uv run python scripts/download_model.py qwen4-35b-a3b-dflash2")
        c = json.loads((path / "config.json").read_text())
        f = c["dflash_config"]
        if c["architectures"] != ["DFlash2DraftModel"] or c["hidden_size"] != hidden_size:
            raise ValueError(f"{path} is no DFlash2 draft model for this model")
        same = {"conv_kernel_size": 2, "attention_mode": "gqa", "output_multiplier": 1.0, "final_logit_softcapping": None}
        other = {k: f[k] for k, v in same.items() if f[k] != v}
        if other or not c["is_causal"] or c["block_size"] > K.BLOCK:
            raise ValueError(f"{path}: not supported: {other or 'is_causal, block_size'}")
        self.H, self.D, self.eps = hidden_size, c["head_dim"], c["rms_norm_eps"]
        self.heads, self.kv_heads = c["num_attention_heads"], c["num_key_value_heads"]
        self.window, self.most = c["sliding_window"], c["block_size"] - 1
        self.taps = [k + 1 for k in f["target_layer_ids"]]      # layers whose attention's input is part of the context
        self.top_k, n = f["selector_top_k"], c["num_hidden_layers"]
        st = SafetensorsDir(path)
        up = lambda a: DT.from_numpy(np.ascontiguousarray(a), "bf16")
        q8 = lambda *names: QWeight.quantize(up(np.concatenate([st.get(x) for x in names])))
        # the projection of the hidden states, a part for each layer they come from
        self.fc = [QWeight.quantize(up(st.get("fc.weight")[:, i * self.H : (i + 1) * self.H])) for i in range(len(self.taps))]
        self.hidden_norm, self.norm = up(st.get("hidden_norm.weight")), up(st.get("norm.weight"))
        self.layers = []
        for p in (f"layers.{i}." for i in range(n)):
            a, m = p + "self_attn.", p + "mlp."
            self.layers.append({
                "n1": up(st.get(p + "input_layernorm.weight")), "n2": up(st.get(p + "post_attention_layernorm.weight")),
                "qkv": q8(a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"), "o": q8(a + "o_proj.weight"),
                "gu": q8(m + "gate_proj.weight", m + "up_proj.weight"), "down": q8(m + "down_proj.weight"),
                **{k + x: y for k, name in (("a_", "attention_conv."), ("m_", "mlp_conv.")) for x, y in
                   (("base", up(st.get(p + name + "base_kernel"))), ("proj", q8(p + name + "kernel_projection.weight")))}})
        attn = [f"layers.{i}.self_attn." for i in range(n)]
        self.context_kv = q8(*(a + x for a in attn for x in ("k_proj.weight", "v_proj.weight")))      # of all layers at once
        self.q_norm, self.k_norm = (up(np.stack([st.get(a + x) for a in attn])) for x in ("q_norm.weight", "k_norm.weight"))
        self.inv_freq = DT.from_numpy((c["rope_theta"] ** (-np.arange(0, self.D, 2) / self.D)).astype(np.float32))
        self.k, self.v = (DT.zeros((contexts, n, self.kv_heads, self.window, self.D)) for _ in range(2))
        s = "candidate_selector."
        self.select = up(st.get(s + "hidden_projection.weight"))
        # in RAM (a quarter of a GB): 16 rows for each proposed token are read per pass
        self.before, self.after = (np.array(st.get(s + x)) for x in ("predecessor_codebook", "successor_codebook"))
        self.embed, self.mask = embed, np.array(embed[f["mask_token_id"]])
        self.info, self.x = DT.zeros((K.ROWS, 8), "i32"), DT.zeros((K.ROWS, self.H))
        self.arena, self.graph, self.out = Arena(self.ARENA), None, None
        dev.sync()
        log.info("DFlash2 draft model loaded in %.1f s", time.perf_counter() - t)

    # ---- context
    def new_context(self, T: int) -> DT:
        return DT.empty((T, self.H), "f32").zero_()

    def add_context(self, layer: int, h: DT, context: DT):
        """During a step of the main model: h [T, H] goes into the attention of `layer`, one of self.taps."""
        K.add(matmul(h, self.fc[self.taps.index(layer)], DT.empty(context.shape, "f32")), context)

    def store(self, context: DT, rows, positions, slots):
        """Keep these rows of a step's context, each at its position in one of the slots."""
        n = len(rows)
        x, h = DT.empty((pad16(n), self.H), "f32"), DT.empty((pad16(n), self.H))
        elementwise.embedding(padded(rows), context, x)
        norm.rmsnorm(x, self.hidden_norm, h, self.eps, offset=0.0)
        kv = matmul(h, self.context_kv)
        K.store_context(kv.view(kv.shape[0], -1, self.D), padded(slots), padded(positions), self.k_norm, self.inv_freq,
                        self.k, self.v, n, self.eps)

    # ---- drafts
    def _pass(self) -> DT:
        """[ROWS, H]: the normed output for the inputs self.x (which it overwrites) and self.info."""
        T, H, eps, x, info = K.ROWS, self.H, self.eps, self.x, self.info
        new = lambda: DT.empty((T, H))
        h = norm.rmsnorm(x, self.layers[0]["n1"], new(), eps, offset=0.0)
        for i, L in enumerate(self.layers):
            after = self.layers[i + 1]["n1"] if i + 1 < len(self.layers) else self.norm
            c = matmul(h, L["a_proj"])
            qkv = matmul(K.conv(h, c, L["a_base"], info, new()), L["qkv"])
            y = K.attention(qkv, info, self.q_norm, self.k_norm, self.inv_freq, self.k, self.v,
                            DT.empty((T, self.heads, self.D)), i, eps)
            h = K.conv_add_norm(matmul(y.view(T, -1), L["o"]), c, L["a_base"], info, x, L["n2"], new(), eps)
            c = matmul(h, L["m_proj"])
            y = matmul(matmul_silu_mul(K.conv(h, c, L["m_base"], info, new()), L["gu"]), L["down"])
            h = K.conv_add_norm(y, c, L["m_base"], info, x, after, new(), eps)
        return h

    def capture(self):
        """The pass as a CUDA graph, after one that compiles its kernels."""
        with Workspace.paused():
            self._pass()
            dev.sync()
            gb = dev.stream().create_graph_builder()
            gb.begin_building()
            with dev.use_stream(gb.stream), self.arena:
                self.out = self._pass()
            gb.end_building()
            self.graph = gb.complete()

    def start(self, requests, most: int, head: DT, ids=None):
        """Launch a pass for requests [(context slot, first position it has, position of the last token, last token)]: `most`
        tokens for each. head: LM head, ids: the token of each of its rows (default: itself). -> what finish() needs"""
        n, L = len(requests), 1 + most
        assert 0 < n <= K.REQUESTS and 0 < most <= self.most and n * L <= K.ROWS
        info, x = np.zeros((K.ROWS, 8), np.int32), np.zeros((K.ROWS, self.H), np.uint16)
        info[: n * L, 0] = np.tile(np.arange(L), n)
        x[: n * L] = self.mask
        for b, (slot, first, pos, token) in enumerate(requests):
            info[b, 1:6] = b * L, L, pos, slot, max(first, pos - self.window)
            x[b * L] = self.embed[token]
        self.info.copy_from_host(info, sync=False)
        self.x.copy_from_host(x, sync=False)
        if self.graph is None:
            h = self._pass()
        else:
            self.graph.launch(dev.stream())
            h = self.out
        logits = matmul(h, head, DT.empty((K.ROWS, head.shape[0]), "f32"))
        return K.top(logits, n * L, self.top_k), matmul(h, self.select), [r[3] for r in requests], L, ids

    def finish(self, started) -> list[tuple[list[int], list[float]]]:
        """For each request the tokens, each the best one after those before it, and their probabilities among the candidates."""
        (values, columns), weights, last, L, ids = started
        n = len(last)
        rows = np.arange(n * L).reshape(n, L)[:, 1:]            # (nothing is proposed for the last token itself)
        values, columns = values.numpy()[rows], columns.numpy()[rows]
        tokens = columns if ids is None else np.asarray(ids)[columns]                               # [n, L - 1, 16]
        w = weights.numpy()[rows][:, :, None]
        after = bf16_to_f32(self.after[tokens])
        out = []
        for b in range(n):
            before, toks, probs = last[b], [], []
            for j in range(L - 1):
                score = values[b, j] + after[b, j] @ (bf16_to_f32(self.before[before]) * w[b, j, 0])
                p = np.exp(score - score.max())
                k = int(p.argmax())
                before = int(tokens[b, j, k])
                toks.append(before)
                probs.append(float(p[k] / p.sum()))
            out.append((toks, probs))
        return out
