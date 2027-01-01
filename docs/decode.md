# Decode

What makes a decode step short. How one step gives more than one token is in [speculative-decoding.md](speculative-decoding.md).
Part of the [optimizations](optimizations.md). How to read the numbers: [measuring.md](measuring.md).

- [CUDA graphs](#cuda-graphs)
- [Kernels](#kernels): GEMMs, hyper-connections, blocks per SM, int8 activations, compiling
- [Output vocabulary](#output-vocabulary)
- [Sampling](#sampling)

## CUDA graphs

Code: `_graph_step`, `_capture`, `_DecodeGraph` in `model/qwen4.py`; `Arena` in `runtime/tensor.py`.

A decode step launches about 950 small kernels. From Python that took about 10 ms, longer than the GPU
needed at the time. Decode and verify steps are now captured once as a CUDA graph and replayed with a
single launch.

- There is one graph per number of tokens in the step, number of requests, block table width and dense or sparse
  attention. Which tokens belong to which request is input: 8 requests with drafts need 9 graphs, not one for each
  combination of draft counts. A new graph's step runs eagerly once, which compiles its kernels, and is captured the
  next time it comes.
- Graphs record addresses, so inputs are copied into fixed buffers and temporaries come from a bump
  allocator (`Arena`) that all graphs share.
- The results are bit-identical to eager execution.
- **One upload.** The ten small arrays that describe a step are parts of one buffer. To build them takes 40 instead of
  87 us, and one copy instead of ten puts them in a graph's buffers: 3 instead of 32 us.

## Kernels

### Split-K GEMM

The hyper-connection "down" projection has only 272 outputs but 8,192 inputs. A normal GEMM gives it 17
blocks, too few to fill the GPU. `matmul_splitk` splits the input dimension over 16 blocks per output
tile, and the next kernel sums the partial results. It is used only for up to 16 rows; prefill has
enough rows already.

### Hyper-connection kernels

Every layer mixes 4 residual streams of 2,048 values twice, so these small kernels run 81 times per step.
Mix and update gave each token one block for all 8,192 values, so a one-token step used one of the
GPU's 36 SMs.

- **Up projection and mix in one kernel** (`matmul_hc_mix`): a block has 32 columns of all 4 streams, 64 blocks in all.
  11.8 us instead of 11.5 + 6.9 at the time. For up to 16 rows.
- **Update** (`hc_update`): a block per stream for up to 16 tokens, 8.2 -> 6.9 us. With hundreds of tokens
  a block per token is faster.
- **Mix in prefill** (`hc_mix`): 512 columns per block, 411 -> 251 us for 2,048 tokens. That is too little of a
  chunk to show in the time to first token.

Results are bit-identical. Together: decode of one request 97.6 -> 101.1 tok/s with MTP (`bench/run.py`, two runs each).

### Smaller kernel choices

- **Fused epilogues**: SwiGLU runs inside the gate/up GEMM, and a residual update and the following norm
  are one kernel (`hc_update`). In decode, three more pairs share a launch: the shared expert is one more row
  tile of the routed experts' GEMMs (`_moe_gate_up_shared`, `_moe_down_shared`), the weighted sum of the experts
  is made where the residual is updated (`moe_combine_update`), and the gated norm of a DeltaNet layer runs at the end of
  the delta rule. Together 118.3 -> 120.9 tok/s with the same bits.
- **16-row queries in decode attention**: each group of query heads is zero-padded to 16 rows, because
  the tensor cores run far below their rate on fewer (1.7x end to end when measured).
- **Flash-decoding**: decode attention gives each block 256 keys, then merges the partial softmax results. The size
  is fixed: if it depended on the number of tokens in the step, so would the rounding, and the output on the drafts.
- **Padding to 16**: batch-dependent sizes are padded to a multiple of 16, so a few compiled kernel
  variants serve every batch.

### Blocks per SM

`occupancy` is the number of a kernel's blocks that share an SM. More of them keep it busy while some wait for memory,
but each gets fewer registers. The best number is not obvious and can change when a kernel does, so most kernels were
tried with 1 to 4. These gained:

| Kernel | Before | Now | |
|---|---|---|---|
| Gate/up GEMM of the 8 experts and the shared one, one token | 3 | 2 | 67 -> 46 us |
| Up projection and mix of the hyper-connections | 2 | 3 | 9.6 -> 7.8 us |
| Quantization of the activations, per 4,096-token chunk | not set | 3 | 36 -> 29 ms |
| Top-k of the router, per chunk | not set | 4 | 15 -> 5 ms |
| State chain of the DeltaNet, per chunk | not set | 2 | 38 -> 34 ms |

The first two were timed alone, the others within a prefill step. With the first two, decode went from 123 to 132 tok/s
with one request, 160 to 171 with 2 and 285 to 310 with 8. The results are the same bits. Some values
[hang the GPU](memory.md#expert-scales-in-bf16), so try a new one with a time limit.

### Int8 activations in decode

Code: `moe_gate_up_a8_decode` in `kernels/qwen4.py`, `Qwen4Model.A8_DECODE` (False: bf16, to compare).

With `w8a8` the gate/up GEMM of the experts and of the shared expert has int8 activations in decode as well. It gains little:

- **Speed.** The GEMM takes 28.6 instead of 31.4 us for the 8 experts of one token, and 176 instead of 200 if 2 of them come
  from host memory. A step of one request gets about 1% shorter. Steps of 3 tokens take as long as before, and 8 requests
  had 301 instead of 306 tok/s (other output, so not the same work).
- **Quality.** The same text computed by decoding, 16 tokens per step, against bf16 activations:

| | Positions | Loss (NLL) | KL divergence | Same top token |
|---|---|---|---|---|
| English | 2,032 | 1.514 (-0.002 +- 0.004) | 0.009 | 96.3% |
| Code | 2,032 | 1.189 (-0.000 +- 0.004) | 0.010 | 96.8% |
| Korean (written by the model) | 1,136 | 0.655 (+0.017 +- 0.011) | 0.051 | 94.3% |

**What did not pay off:**

| GEMM | Result |
|---|---|
| All dense ones (attention, DeltaNet, hyper-connections, heads) | a step takes 0.3 to 0.4 ms longer: they wait for the weights, and the activations have to be quantized. KL 0.011 (English), 0.012 (code) and 0.063 (Korean) |
| The experts' down, quantized by itself | 43 -> 55 us for 24 experts |
| - quantized by gate/up, which needs a tile of a whole group | that GEMM: 31 -> 61 us, as the registers do not suffice for the path that stores misses |

Earlier estimates said 5%. A kernel with that path and `occupancy=1` did not come back within 3 minutes (cuda-tile 1.8.1).

### Compiling at start

cuTile compiles a kernel for each set of constants at its first use and keeps it on disk. After an install or a
kernel change, the first requests paid for that: 7 s for a 100-token prompt, 8 s for one of 3,000 tokens, up to 25 s
over a mix of requests. The warm-up now runs a prompt of each size class (`_warmup_sizes`), and the same mix
compiles nothing.

- The first start takes longer: 93 s of warm-up instead of 44. Later starts: 5 s instead of 2.
- The key selection is one kernel for every context length. It used to be one per 1,024 tokens, compiled ahead for
  the whole context.

## Output vocabulary

Code: `engine/output_vocab.py`.

`--output-vocab ko-en`, the server's default (`EngineConfig` and the benchmarks: `all`), loads only the LM head rows of Korean, English, code and symbols: 136,064 of 248,320, 287 instead of
524 MB in int8, which leaves room for more experts. Of the tokens, 112,013 are left out, among them all with Chinese
characters, kana, Cyrillic, Arabic or Thai letters, and longer ones with accented Latin letters.

- **Token ids do not change.** The n-gram table hashes them, so new ids would read other rows. The engine maps the columns of
  the logits to ids after sampling. The tokenizer and the embeddings are the full ones: prompts work in every language.
- **No way around it through bytes.** UTF-8 lead bytes E4 to E9 start only the characters U+4000 to U+9FFF, so the
  tokens that contain them are left out too. Kana and some rare characters could still be spelled byte by byte, as their
  lead byte is shared with "ㅋ" or emoji.
- **ASCII tokens of other languages stay**: they cannot be told from English, names and code.
- **The draft head needs no copy.** The rows of the [draft head](speculative-decoding.md#draft-head) come first, so it is the first 65,536 rows of
  the model's head instead of 138 MB of its own: 86 more expert slots. Median of three runs each, with the same greedy
  output: 8 requests 227.7 -> 235.1 tok/s (5% fewer misses), 1 request 131.8 -> 133.0 (4% fewer), 2 requests 180.7 -> 182.1.
- **Asked for Chinese, the model does not refuse.** It answers in another language or leaves words out.

## Sampling

Code: `kernels/sampling.py`.

- **Two stages.** Blocks over (row, vocabulary chunk) reduce each row to statistics and its top 32
  candidates per chunk; one block per row then picks the token among them. It falls back to the full row
  only if the candidates may not contain every token to keep. The sampled tokens are the same as with
  one block per row.
- **No sort**: the top-k / top-p threshold is found by bisection, and the Gumbel-max trick draws the
  token with a single argmax.

With the 248K vocabulary and top-k 20, one row went from 1.73 to 0.04 ms.
