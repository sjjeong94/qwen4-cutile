# Prefill

What makes the time to the first token short. Attention over long prompts is in [long-contexts.md](long-contexts.md), and prompts
next to other requests in [scheduling.md](scheduling.md). Part of the [optimizations](optimizations.md). How to read the numbers:
[measuring.md](measuring.md).

## Chunk size

A prefill step processes up to 4,096 tokens (`--max-num-batched-tokens`). Larger chunks put more tokens
on each expert, so an uncached expert crosses PCIe fewer times per prompt. The costs are about 240 fewer
expert slots (more workspace), and that new requests wait longer for the step of another prompt.

## Missing experts

Code: `begin_prefill`, `ensure`, `prefetch`, `end_prefill` of `ExpertStore`; `_moe` in `model/qwen4.py`.

PCIe decides the speed of a prefill, of short prompts above all: 512 tokens miss about 67 experts per layer,
4.5 GB in all, which takes 0.36 s at full PCIe speed. A prefill step reads each layer's routing on the
host, so it knows the missing experts before their GEMMs run.

- **Each missing expert is copied once.** Read in place by the GEMMs, as decode does, it crosses PCIe slower
  than a copy and once per row tile.
- **The cached experts' GEMMs run during the copies.** The missing experts follow in groups of 32
  (`COPY_GROUP`).
- **Up to 32 experts are copied one layer ahead** (`MAX_AHEAD`), while PCIe would be idle: the next layer's
  uncached experts that recent prefills used most. One per 16 tokens of the chunk, because a short chunk
  uses fewer of them: of the top 32, 92% are used at 512 tokens and 66% at 128. A wrong guess delays copies
  that are needed, so more is not better: with 64 per layer, 1,024 tokens took 0.65 s instead of 0.52 s.
  The first layers' are copied while the host reads the n-gram rows.
- **No memory is set aside.** The copies go into 256 slots borrowed from the cold end of the LRU for the step.
- **The output is the same**, bit for bit: only where the GEMMs read the weights changes.

## Which experts stay cached

A long chunk uses nearly every expert of every layer. Keeping them all made the LRU thrash, which evicted the
experts decode needed. An expert stays only if it fills 4 row tiles (`COPY_MIN_TILES`) or at least 5% of
the chunk's tokens chose it (`KEEP_SHARE`). The second rule is for short prompts, whose experts the answer
is likely to use as well: decode right after a 512-token prompt went from 84 to 100 tok/s.

| Prompt | Time to first token before | After | Decode right after, before | After |
|---|---|---|---|---|
| 64 tokens | 0.24 s | 0.20 s | | |
| 128 tokens | 0.32 s | 0.28 s | 62 tok/s | 82 tok/s |
| 256 tokens | 0.34 s | 0.32 s | | |
| 512 tokens | 0.53 s | 0.44 s | 67 tok/s | 81 tok/s |
| 1,024 tokens | 0.71 s | 0.54 s | | |
| 2,048 tokens | 0.94 s | 0.86 s | 60 tok/s | 69 tok/s |
| 8,188 tokens | 3.25 s | 3.14 s | | |

Medians over 2 to 8 prompts from mixed topics, two runs each; n-gram rows in the page cache, no prefix cache,
decode over the first 32 tokens. "Before" read missing experts in place, except that chunks from 2,048
tokens copied all of the next layer's uncached experts ahead (8,188 tokens without that: 3.67 s).

## Int8 activations

Code: `A8_ROWS` and `quantize_act` in `kernels/gemm.py`, `_moe_gate_up_a8w4` and `_moe_down_a8w4` in `kernels/qwen4.py`.

The GPU's tensor cores multiply int8 several times faster than bf16. A prefill GEMM works on many tokens per weight and is bound
by the multiplication, so prefill steps round the activations to int8 as well: one scale per row and group of 128 values. Weights
stay as they are. Decode steps are bound by reading the weights, and only one of their GEMMs [does
it](decode.md#int8-activations-in-decode).

- **Quantized once.** A layer's input is quantized per token, before its rows are gathered for the experts (8 per
  token). The gate/up GEMM writes int8 directly for the down GEMM. No more memory than before (529 MiB per 4,096-token
  chunk).
- **Four weights per operation.** The expert GEMMs unpack the int4 weights as 32-bit words. The weights are stored
  plus 8, which comes off the products as 8 times the sum of the activations, exactly. All of gate is computed before
  all of up, or the registers do not suffice. 768 tiles of 64 rows: gate/up 3.16 -> 2.79 ms, down 1.92 -> 1.22 ms, the
  same bits.
- **Every prefill step, however short.** int8 only for more than 256 tokens was as fast, but then the few tokens left
  after a prefix cache hit were computed in another way than in the whole prompt, and answers could depend on the cache.
  Now they are bit-identical, as with bf16.
- **One layer keeps bf16 activations**: the up projection of the hyper-connections. It caused 4/5 of the KL divergence of
  all layers together (0.0022 of 0.0029 in English, 0.0061 of 0.0073 in Korean, with the same expert choices). bf16
  there costs 0.01 s of the 2 s for 8,192 tokens.

| | `--weight-dtype int8` | `w8a8` (default) |
|---|---|---|
| Gate/up GEMM, 256 tiles of 64 rows | 3.67 ms | 1.05 ms |
| 128-token prompt | 0.136 s | 0.112 s |
| 1,024 tokens | 0.44 s | 0.38 s |
| 8,192 tokens | 2.80 s | 1.99 s |

(Prefill step only, n-gram rows in the page cache.)

**Quality.** The model predicts text as well as before, but not bit-identically: the distributions move about 1.5 times
as much as by computing the prompt in chunks of 512 instead of 1,024 tokens. Prompts of 20K tokens, 2,560 positions each:

| Against `int8` | Loss (NLL) | KL divergence | Same top token | KL of the other chunk size |
|---|---|---|---|---|
| English | 1.033 (-0.004 +- 0.003) | 0.010 | 96.6% | 0.007 |
| Code | 0.816 (+0.000 +- 0.004) | 0.011 | 97.1% | 0.008 |
| Korean | 2.733 (-0.001 +- 0.007) | 0.029 | 92.4% | 0.020 |

Of 240 numbers hidden in [long documents](long-contexts.md#similar-facts-in-long-documents) (72K to 104K tokens) it finds 215, with
`int8` 209: 10 fixed, 4 broken.

4-bit activations (NVFP4: E2M1 values, a scale per 16) make the gate/up GEMM twice as fast again, 0.49 ms, but cost
quality: KL 0.026 in English, 0.023 in code and 0.100 in Korean, where int8 had 0.010, 0.010 and 0.027 (a smaller test of
an earlier version, 1,280 positions each). The idea of quantized activations in prefill is from [Basalt](https://github.com/jesdga95/basalt), which uses that
format.

## Gated DeltaNet in chunks

Code: `delta_rule_chunked` in `kernels/gdn.py`.

The recurrence is sequential by definition. Prefill rewrites it over 64-token chunks in three passes:
everything that does not depend on the state (parallel), the state chain (serial, but only a few matrix
products per chunk), and the outputs (parallel). The 64x64 triangular inverse in the first pass is built
from 16x16 blocks, which leaves 15 dependent steps instead of 63.
