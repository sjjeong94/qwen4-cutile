"""Qwen4 GPU model vs the numpy reference on real weights. Slow (~5 min); needs models/Qwen4-35B-A3B
and ~18 GB of free RAM (the int4 experts are pinned in host memory). Run it in its own unit so that
memory pressure cannot take the terminal down with it:
  systemd-run --user --scope -p MemoryMax=26G uv run python -m unittest tests.test_qwen4_model -v

What is compared: the GPU model runs every case first and records which experts each token chose;
then (the GPU model closed, so the two never hold memory together) the reference reruns each case
with the same int4 experts (the int4 cache; the quantizer is checked against numpy in
tests/kernels/test_qwen4_kernels.py) and the same expert choices. Bar: cosine > 0.995, same argmax
(or one that the reference scores within 0.05 of its best).

Why force the choices: a token's top 8 of 256 experts often has a near-tie at the boundary, and
bf16 activations flip a few per layer (1-19 of 30 tokens here), which then compounds (free-running:
last-token cosine ~0.994, a few argmax flips). Forced, the cosine is ~0.9997. What int4 costs
against the bf16 checkpoint is printed against the HF logits (bench/results/qwen4-golden.npz).
"""

import gc
import os
import unittest
from dataclasses import replace

import numpy as np

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")
GOLDEN = "bench/results/qwen4-golden.npz"
GOLDEN_LONG = "bench/results/qwen4-golden-long.npz"   # ~2400 tokens: past the indexer budget


def text_ids(n):
    """The first n tokens of a text of this repository."""
    from tokenizers import Tokenizer

    from qwen4_cutile.model.registry import tokenizer_dir
    with open("docs/optimizations.md") as f:
        return Tokenizer.from_file(str(tokenizer_dir(MODEL) / "tokenizer.json")).encode(f.read()).ids[:n]


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


@unittest.skipUnless(os.path.isdir(MODEL), "model not downloaded")
class Qwen4ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        from qwen4_cutile.chat_template import ChatTemplate
        from qwen4_cutile.engine.engine import EngineConfig
        from qwen4_cutile.model.config import Qwen4Config
        from qwen4_cutile.model.qwen4 import Qwen4Model, dequantize_expert, open_expert_cache
        from qwen4_cutile.model.qwen4_reference import Qwen4Reference, RefState
        from qwen4_cutile.model.registry import tokenizer_dir

        td = tokenizer_dir(MODEL)
        tok = Tokenizer.from_file(str(td / "tokenizer.json"))
        prompt = ChatTemplate.from_file(td).render([{"role": "user", "content": "Write a haiku about GPUs."}],
                                                   enable_thinking=False)
        ids = cls.ids = tok.encode(prompt, add_special_tokens=False).ids
        n = len(ids)
        long_ids = ids + [(i * 7919) % 50000 + 1000 for i in range(300 - n)]

        # ---- GPU: every case, keeping (logits, expert choices) per step
        wd = os.environ.get("SERVE_WEIGHT_DTYPE", EngineConfig.__dataclass_fields__["weight_dtype"].default)
        cls.model = Qwen4Model(MODEL, weight_dtype=wd, reserve_bytes=3 * 2**30)
        print(f"\n  weights {wd}")
        g = cls.gpu = {}
        cache = cls.new_cache()
        g["prefill"] = cls.run_seq([ids], cache=cache, logits_all=True)[0]
        toks = [int(np.argmax(g["prefill"][0][-1]))]
        steps = []
        for j in range(4):
            steps += cls.run_seq([[toks[-1]]], start=n + j, cache=cache)
            toks.append(int(np.argmax(steps[-1][0][-1])))
        g["decode"] = steps
        g["chunked"] = cls.run_seq([ids[: n // 3], ids[n // 3 :]])
        g["long"] = cls.run_seq([long_ids], slot=0, blocks=(3, 1, 4, 0, 6))[0]
        g["batch_pre"], g["batch"] = cls.run_batch(toks[0])
        g["verify"] = cls.run_verify(toks)
        sparse_ids = cls.sparse_ids()
        if sparse_ids:   # prefill 2048 + rest, then decode 3: the selection on both paths
            cache = cls.new_cache(blocks=48)
            a, b = sparse_ids[:2048], sparse_ids[2048:-3]
            g["sparse"] = cls.run_seq([a], cache=cache, blocks=cls.SPARSE_BLOCKS)
            g["sparse"] += cls.run_seq([b], start=len(a), cache=cache, blocks=cls.SPARSE_BLOCKS, logits_all=True)
            g["sparse"] += [cls.run_seq([[t]], start=len(sparse_ids) - 3 + j, cache=cache, blocks=cls.SPARSE_BLOCKS)[0]
                            for j, t in enumerate(sparse_ids[-3:])]
        g["attention"] = cls.run_attention()
        g["attention_images"] = cls.run_attention(cls.rope())
        g["images"] = cls.run_seq([long_ids[:101], long_ids[101:-2]] + [[t] for t in long_ids[-2:]], slot=0,
                                  blocks=(3, 1, 4, 0, 6), rope=cls.rope())
        g["hf"] = []
        if os.path.exists(GOLDEN):
            z = np.load(GOLDEN)
            for p in range(4):
                lg = cls.run_seq([z[f"ids{p}"].tolist()], slot=0)[0][0][-1]
                g["hf"].append((lg, z[f"logits{p}"][-1]))
        cls.model.experts.close()
        del cls.model
        gc.collect()

        # ---- reference: the same experts, the same expert choices
        experts = open_expert_cache(Qwen4Config.from_model_dir(MODEL), MODEL)
        ref = Qwen4Reference(MODEL, expert_fn=lambda i, e: dequantize_expert(experts, i, e))

        def run(tokens, routes, st):
            ref.force_routes = routes
            return ref.forward(tokens, st)

        r = cls.ref = {}
        st = RefState()
        r["prefill"] = run(ids, g["prefill"][1], st)
        r["decode"] = [run([t], rt, st)[-1] for t, (_, rt) in zip(toks[:4], steps)]
        st = RefState()
        r["chunked"] = [run(c, rt, st)[-1] for c, (_, rt) in zip([ids[: n // 3], ids[n // 3 :]], g["chunked"])]
        r["long"] = run(long_ids, g["long"][1], RefState())[-1]
        st = RefState()
        run(ids, g["batch_pre"][1], st)                    # sequence B's prefill, a step of its own
        rb = g["batch"][1]
        r["batch"] = (run(ids, {i: x[:n] for i, x in rb.items()}, RefState())[-1],
                      run([toks[0]], {i: x[n:] for i, x in rb.items()}, st)[-1])
        (_, pre_rt), (_, ver_rt), (_, after_rt) = g["verify"]
        st = RefState()
        run(ids, pre_rt, st)
        r["verify"] = run(cls.verify_tokens(toks), ver_rt, st)
        st = RefState()                                    # the rollback kept 2 of the 3 tokens
        run(ids, pre_rt, st)
        run(cls.verify_tokens(toks)[:2], {i: x[:2] for i, x in ver_rt.items()}, st)
        r["after_rollback"] = run([toks[2]], after_rt, st)[-1]
        if sparse_ids:
            st = RefState()
            parts = [sparse_ids[:2048], sparse_ids[2048:-3]] + [[t] for t in sparse_ids[-3:]]
            r["sparse"] = [run(p, rt, st) for p, (_, rt) in zip(parts, g["sparse"])]
        st = RefState(rope=cls.rope())
        parts = [long_ids[:101], long_ids[101:-2]] + [[t] for t in long_ids[-2:]]
        r["images"] = [run(p, rt, st)[-1] for p, (_, rt) in zip(parts, g["images"])]
        ref.cfg = replace(ref.cfg, indexer_budget=256)
        for name, rope in ("attention", None), ("attention_images", cls.rope()):
            st, r[name] = RefState(rope=rope), []
            for part, layers in zip(cls.attention_parts(), g[name]):
                r[name].append({i: ref.attention(i, x, st) for i, (x, _) in layers.items()})
                st.pos += len(part)
        del ref, experts

    SPARSE_BLOCKS = tuple(int(b) for b in np.random.default_rng(1).permutation(48)[:40])

    @staticmethod
    def sparse_ids():
        if not os.path.exists(GOLDEN_LONG):
            return None
        return np.load(GOLDEN_LONG)["ids"].tolist()

    # ---- GPU helpers (class methods: they run in setUpClass)
    @classmethod
    def new_cache(cls, slots=3, blocks=16):
        from qwen4_cutile.model.qwen4 import Qwen4Cache
        return Qwen4Cache(cls.model.cfg, slots, blocks)

    @classmethod
    def run_seq(cls, chunks, slot=1, blocks=(5, 2, 7, 0, 9, 3), cache=None, start=0, logits_all=False, rope=None):
        """[(logits [rows, vocab], expert choices {layer: [tokens, k]})] per chunk."""
        from qwen4_cutile.model.batch import ForwardBatch, SeqInput
        cache = cache or cls.new_cache()
        pos, out = start, []
        for chunk in chunks:
            rows = len(chunk) if logits_all else 1
            b = ForwardBatch([SeqInput(chunk, pos, slot=slot, block_table=list(blocks), logit_rows=rows, rope=rope)],
                             cache.block_size)
            lg, _ = cls.model.forward(b, cache, return_hidden=True)
            out.append((lg.numpy()[:rows], dict(cls.model._routes)))
            pos += len(chunk)
        return out

    @staticmethod
    def rope():
        """The rotary positions of a sequence with two images: the first goes on in the second step of the `images` case, the
        second in that of attention_parts. (Only the positions: the tokens there are text.)"""
        from qwen4_cutile.model.mrope import ImageSpan, RopePositions
        return RopePositions([ImageSpan(50, 9, 13, b""), ImageSpan(501, 10, 23, b"")])

    @staticmethod
    def attention_parts():
        """Two prefill chunks and three decode steps."""
        ids = text_ids(1000)
        return [ids[:600], ids[600:-3]] + [[t] for t in ids[-3:]]

    @classmethod
    def run_attention(cls, rope=None):
        """{layer: (input, output)} of the attention layers for each of attention_parts. The queries from 259 on see 256
        keys (64 groups) that the indexer selects."""
        cfg, run, out = cls.model.cfg, cls.model._attention, []

        def record(i, L, cache, h, batch, plan):
            y = run(i, L, cache, h, batch, plan)
            out[-1][i] = [t.numpy()[: batch.num_tokens] for t in (h, y)]
            return y

        cls.model.cfg, cls.model._attention = replace(cfg, indexer_budget=256), record
        cache, pos = cls.new_cache(blocks=48), 0
        for part in cls.attention_parts():
            out.append({})
            cls.run_seq([part], start=pos, cache=cache, blocks=cls.SPARSE_BLOCKS, rope=rope)
            pos += len(part)
        cls.model.cfg = cfg
        del cls.model._attention      # (the method again)
        return out

    @staticmethod
    def verify_tokens(toks):
        return [toks[0], toks[1], 777]   # the last "draft" is wrong

    @classmethod
    def run_verify(cls, toks):
        """A speculative verify step (3 tokens of one sequence on the decode path), then a rollback
        that keeps 2 of them and a decode step after it."""
        from qwen4_cutile.model.batch import ForwardBatch, SeqInput
        cache, blocks, n = cls.new_cache(), [5, 2, 7], len(cls.ids)
        pre = cls.run_seq([cls.ids], slot=1, blocks=blocks, cache=cache)[0]
        b = ForwardBatch([SeqInput(cls.verify_tokens(toks), n, 1, blocks, decode=True, logit_rows=3, spare=2)],
                         cache.block_size)
        res = cls.model.step(b, cache, collect=True)
        ver = (res.logits.numpy()[:3], dict(cls.model._routes))
        cls.model.rollback(cache, res, [(1, 2, 1)])
        after = cls.run_seq([[toks[2]]], slot=1, blocks=blocks, cache=cache, start=n + 2)[0]
        return pre, ver, after

    @classmethod
    def run_batch(cls, nxt):
        """Sequence B prefilled alone, then one step with A prefilling and B decoding."""
        from qwen4_cutile.model.batch import ForwardBatch, SeqInput
        cache = cls.new_cache()
        pre = cls.run_seq([cls.ids], slot=2, blocks=(8, 9), cache=cache)[0]
        b = ForwardBatch([SeqInput(cls.ids, 0, 0, [1, 4]), SeqInput([nxt], len(cls.ids), 2, [8, 9])],
                         cache.block_size)
        lg, _ = cls.model.forward(b, cache, return_hidden=True)
        return pre, (lg.numpy()[:2], dict(cls.model._routes))

    def check(self, got, ref):
        c = cos(got, ref)
        self.assertGreater(c, 0.995, f"cosine {c:.5f}")
        # the same argmax, or a tie: logits differ from the reference by ~0.04-0.15 (rms)
        self.assertLess(float(ref.max() - ref[np.argmax(got)]), 0.05, f"{np.argmax(got)} != {np.argmax(ref)}")
        return c

    # ---- tests
    def test_prefill_every_position(self):
        cs = [self.check(g, w) for g, w in zip(self.gpu["prefill"][0], self.ref["prefill"])]
        print(f"\nprefill cosine: min {min(cs):.5f} last {cs[-1]:.5f}")

    def test_decode(self):
        cs = [self.check(g[0][0], r) for g, r in zip(self.gpu["decode"], self.ref["decode"])]
        print("\ndecode cosine:", " ".join(f"{c:.5f}" for c in cs))

    def test_chunked_prefill(self):
        cs = [self.check(g[0][0], r) for g, r in zip(self.gpu["chunked"], self.ref["chunked"])]
        print("\nchunked cosine:", " ".join(f"{c:.5f}" for c in cs))

    def test_attention_layers(self):
        """Attention with the indexer's selection, every layer with the input it had in the GPU model: errors do not add up
        over the layers, so all tokens can be compared. (Up to 1.5% differ more than the others, because groups of keys
        with nearly the same score changed places. With the mask of the next query it would be 75%.)"""
        self.check_attention("attention")

    def test_attention_layers_with_images(self):
        self.check_attention("attention_images")

    def test_images(self):
        """The whole model with the rotary positions of a sequence with an image: two chunks and two decode steps."""
        cs = [self.check(g[0][0], r) for g, r in zip(self.gpu["images"], self.ref["images"])]
        print("\nimage positions cosine:", " ".join(f"{c:.5f}" for c in cs))

    def check_attention(self, name):
        cs = []
        for got, want in zip(self.gpu[name], self.ref[name]):
            cs.append(np.array([[cos(a, b) for a, b in zip(got[i][1], want[i])] for i in got]))
        for c in cs[:2]:
            print(f"\nattention cosine: median {np.median(c):.5f}, below 0.998: {100 * np.mean(c < 0.998):.1f}%", end="")
            self.assertGreater(np.median(c), 0.999)
            self.assertLess(np.mean(c < 0.998), 0.05)
        print(f"\nattention cosine, decode: min {np.min(cs[2:]):.5f}")
        self.assertGreater(np.min(cs[2:]), 0.99)

    @unittest.skipUnless(os.path.exists(GOLDEN_LONG), "no long prompt (bench/qwen4_hf_stream.py golden --long-file)")
    def test_sparse_attention(self):
        """Past indexer_budget + 3 tokens (~2400): the indexer's top-512 group selection, in a prefill
        chunk and in decode steps. Last 32 rows of the second chunk, and every decode step."""
        g, r = self.gpu["sparse"], self.ref["sparse"]
        cs = [self.check(g[1][0][-k], r[1][-k]) for k in range(1, 33)]
        cd = [self.check(g[2 + j][0][-1], r[2 + j][-1]) for j in range(3)]
        print("\nsparse cosine: chunk min %.5f median %.5f, decode %s" % (min(cs), np.median(cs),
              " ".join(f"{c:.5f}" for c in cd)))
        z = np.load(GOLDEN_LONG)
        hf = z["logits"]
        k = min(len(hf) - 3, 32)
        ch = [cos(g[1][0][-j], hf[-j - 3]) for j in range(1, k + 1)]
        print("  vs HF (int4 experts): cosine median %.5f" % np.median(ch))

    def test_long_prompt(self):
        """300 tokens: several GDN chunks and attention tiles, the 64-row MoE tiles, many experts."""
        print("\nlong prompt cosine:", f"{self.check(self.gpu['long'][0][0], self.ref['long']):.5f}")

    def test_batch(self):
        """Two sequences in one step (one prefilling, one decoding) give their own results."""
        lg = self.gpu["batch"][0]
        print("\nbatch cosine:", f"{self.check(lg[0], self.ref['batch'][0]):.5f}",
              f"{self.check(lg[1], self.ref['batch'][1]):.5f}")

    def test_verify_and_rollback(self):
        """A 3-token verify step (decode path, experts grouped on the device), then the GDN, PLE conv
        and n-gram state taken back to 2 tokens and one more decode step."""
        cs = [self.check(g, r) for g, r in zip(self.gpu["verify"][1][0], self.ref["verify"])]
        c = self.check(self.gpu["verify"][2][0][0], self.ref["after_rollback"])
        print("\nverify cosine:", " ".join(f"{x:.5f}" for x in cs), f"after rollback {c:.5f}")

    def test_quality_vs_hf(self):
        """int4 experts and int8 dense weights against the bf16 HF model (reported; loose bound)."""
        if not self.gpu["hf"]:
            self.skipTest("no HF golden logits")
        for p, (got, want) in enumerate(self.gpu["hf"]):
            print(f"\n  HF prompt {p}: cosine {cos(got, want):.5f}, argmax "
                  f"{'same' if np.argmax(got) == np.argmax(want) else 'differs'}", end="")
            self.assertGreater(cos(got, want), 0.9)


if __name__ == "__main__":
    unittest.main()
