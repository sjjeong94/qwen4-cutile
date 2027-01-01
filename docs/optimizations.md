# Optimizations

What makes `qwen4-cutile` fast and why each piece exists. This page is the overview; the details, and where each piece lives in the
code, are in a document per area.

- [The problem](#the-problem)
- [What was done](#what-was-done)
- [Where time goes now](#where-time-goes-now)

## The problem

Qwen4-35B-A3B is 113.6 GB in bf16. The GPU has 16 GB.

| Part | Read per token | Lives in |
|---|---|---|
| Dense weights (attention, DeltaNet, hyper-connections, shared experts, LM head) | all of it, 2.4 GB in int8 | GPU |
| 10,240 routed experts (40 layers x 256), plus 256 of the MTP layer | 8 per layer, 0.52 GB in int4 | GPU cache + pinned host memory |
| Hashed n-gram table, 41 GB | 16 rows, 72 bytes each in int4 | disk (an int4 copy of 11.5 GB) |
| Token embedding | 1 row | host (memory-mapped checkpoint) |

Three resources limit speed, and each optimization targets one of them:

- **GPU memory bandwidth**, for decode with few requests: a token has to read about 3 GB of weights.
- **PCIe**, for prefill and for many requests: experts missing from the GPU come over a link about 35
  times slower than GPU memory.
- **The host**, whenever the GPU waits for Python, disk reads or a synchronization.

## What was done

Each effect is measured before and after *that* change, so the numbers cannot be compared with each other or added up
([why](measuring.md#reading-the-numbers)).

### Weights and the expert cache

Details: [memory.md](memory.md)

| Optimization | Helps | Measured effect |
|---|---|---|
| [int8 dense, int4 expert weights](memory.md#weight-placement-and-quantization) | everything | makes the model fit |
| [Expert GEMMs read misses from host memory](memory.md#reading-misses-in-place) | decode | step 21.6 -> 18.1 ms |
| [Expert GEMMs store the misses they read](memory.md#storing-misses-on-the-way) | decode | together with [drafting only what is likely](speculative-decoding.md#how-many-drafts), 1 request: 85 -> 99 tok/s; 8 requests: 130 -> 138 |
| [Copy in experts at their second miss](memory.md#admission-with-several-requests) | 4+ requests | +17% to +31% throughput |
| [Less workspace, more expert slots](memory.md#trimming-the-workspace) | everything that misses experts | 8 requests: 143 -> 158 tok/s; 1 request: 101 -> 104 |
| [bf16 expert scales, in pairs](memory.md#expert-scales-in-bf16) | everything that misses experts, decode | 8 requests: 180 -> 200 tok/s; 1 request: 103 -> 109 |
| [Unused KV blocks hold experts](memory.md#kv-memory-as-expert-cache) | everything that misses experts | 8 requests: 212 -> 233 tok/s; 2 requests: 148 -> 156 |
| [Prefill workspace and saved states hold experts](memory.md#memory-that-is-only-sometimes-used) | everything that misses experts | 8 requests: 232 -> 246 tok/s; 1 request: 116 -> 120 |
| [Idle state slots hold experts](memory.md#idle-state-slots) | 1 request, short prompts | 1 request: 134 -> 136 tok/s |
| [Cache bookkeeping in arrays](memory.md#bookkeeping) | short prompts, decode | 1K prompt: 0.41 -> 0.31 s; 1 request: 110 -> 116 tok/s |
| [The same rows for every expert](memory.md#grouping-by-expert) | decode | 1 request: 134.5 -> 139.4 tok/s; 8 requests: 301 -> 306 |
| [Popular experts while nothing runs](memory.md#popular-experts-while-nothing-runs) | short prompts | prompts of 100 tokens: 77 -> 75 ms to the first token |
| [N-gram rows read ahead](memory.md#n-gram-rows) | prefill, 1 request | 8K prompt: 5.0 -> 4.3 s; decode +3% to +6% |
| [N-gram table in int4](memory.md#n-gram-table-in-int4) | new prompts | rows of 2,048 tokens from the disk: 0.55 -> 0.32 s |

### Decode

Details: [decode.md](decode.md)

| Optimization | Helps | Measured effect |
|---|---|---|
| [CUDA graphs](decode.md#cuda-graphs) | decode | step 18.9 -> 14.5 ms |
| [One upload per step](decode.md#cuda-graphs), [fewer pairs to group](memory.md#grouping-by-expert) | decode | 1 request: 131.5 -> 134.5 tok/s |
| [Blocks per SM](decode.md#blocks-per-sm) | decode, prefill | 1 request: 123 -> 132 tok/s; 8 requests: 285 -> 310 |
| [Split-K GEMM for hyper-connections](decode.md#split-k-gemm) | decode | 31.5 -> 5.3 us per GEMM |
| [More blocks for the hyper-connection kernels](decode.md#hyper-connection-kernels) | decode | 16.1 -> 15.3 ms per one-token step |
| [Three more fused kernels](decode.md#smaller-kernel-choices) | decode | 1 request: 118 -> 121 tok/s |
| [Two-stage sampling](decode.md#sampling) | decode | 1.90 -> 0.26 ms per step |

### Speculative decoding

Details: [speculative-decoding.md](speculative-decoding.md)

| Optimization | Helps | Measured effect |
|---|---|---|
| [MTP speculative decoding](speculative-decoding.md#mtp) | up to 8 requests | 1 request: 73 -> 115 tok/s; 2 requests: 114 -> 147; [3 requests](speculative-decoding.md#several-requests): 187 -> 230; 8: 310 -> 331 |
| [Draft only what is likely](speculative-decoding.md#how-many-drafts) | 1 request | together with [storing misses](memory.md#storing-misses-on-the-way), greedy: 85 -> 99 tok/s; at temperature 1: 79 -> 96 |
| [A draft model instead of the MTP](speculative-decoding.md#dflash2) (`--draft dflash2`) | 1 request | 1 request: 137 -> 151 tok/s, up to 40% more in math; several: about the same |
| [Drafts copied from the request's own text](speculative-decoding.md#prompt-lookup) | editing and correcting text | renaming a variable in a file: 186 -> 412 tok/s; text that repeats nothing: unchanged |
| [Draft head over 64K tokens](speculative-decoding.md#draft-head) | 1 request | about +5% to +12% for Korean, English, code and math |

### Prefill

Details: [prefill.md](prefill.md)

| Optimization | Helps | Measured effect |
|---|---|---|
| [4096-token chunks](prefill.md#chunk-size) | prefill | 8K prompt: 6.1 -> 5.0 s |
| [Copy each missing expert once, some a layer ahead](prefill.md#missing-experts) | prefill | 1K prompt: 0.71 -> 0.54 s; 8K prompt: 3.7 -> 3.1 s |
| [Keep only the experts a prompt uses often](prefill.md#which-experts-stay-cached) | prefill, decode after it | 8K prompt: 8.5-9.1 -> 5.3-5.5 s; decode after 512 tokens: 84 -> 100 tok/s |
| [int8 activations](prefill.md#int8-activations) | prefill | 8K prompt: 2.8 -> 2.0 s; four int4 weights unpacked per operation: a layer's expert GEMMs 5.1 -> 4.0 ms |

### Long contexts

Details: [long-contexts.md](long-contexts.md)

| Optimization | Helps | Measured effect |
|---|---|---|
| [Attention over selected keys only](long-contexts.md#attention-over-selected-keys) | long contexts | 0.17 -> 0.04 ms per layer at 30K tokens |
| [Faster key selection, one mask load per tile](long-contexts.md#selecting-the-keys) | prompts over 2K tokens | 28K prompt: 12.2 -> 11.0 s; 126K: 90.9 -> 76.8 s, decode after it: 38 -> 46 tok/s |
| [Queries that share their keys](long-contexts.md#queries-that-share-their-keys) | prompts over 4K tokens | 28K prompt: 7.6 -> 6.2 s; 126K: 55.7 -> 34.8 s |

### Scheduling and prefix caching

Details: [scheduling.md](scheduling.md)

| Optimization | Helps | Measured effect |
|---|---|---|
| [Decode steps during a prefill step](scheduling.md#decode-steps-during-a-prefill-step) | requests next to a new prompt | longest pause: 1.1 -> 0.18 s |
| [Prefix caching](scheduling.md#prefix-caching) | multi-turn chat | second turn over 30K tokens: 0.22 s to first token |
| [Answers in the prefix cache](scheduling.md#answers) | multi-turn chat | first token after an answer of 300 tokens: 140 -> 59 ms; 1,200 tokens: 290 -> 86 ms |
| [Shared system prompts](scheduling.md#shared-system-prompts) | many conversations | 2000-token system prompt: 1.45 -> 0.47 s |
| [States kept inside long prompts](scheduling.md#long-documents) | questions about the same document | first token: 4.1 s, then 0.87 s for the second question and 0.32 s for the third |
| [Conversations replace their own entries](scheduling.md#which-entry-goes) | several conversations | 8 at once: 272 -> 113 ms to the first token, 260 -> 327 tok/s |
| [More KV blocks, and host memory behind them](scheduling.md#kv-in-host-memory) | long conversations and documents in turns | two chats of 18,000 tokens: 2.0 -> 0.36 s to first token |

### Images

Details: [images.md](images.md). The vision encoder's weights stay in host memory and cross PCIe for each image, so that they take
no room from the experts: 0.15 s for an image of 1024 x 1024.

## Where time goes now

Candidates for further work, from profiles taken along the way:

- **One request**: almost all of a step is GPU time. Fewer bytes per token (lower-bit dense weights) or
  better drafts would help most. The dense weights do not go below int8 without a loss of quality
  ([6 bits](dropped-ideas.md), [int4](memory.md#dense-weights-in-int4)).
- **Many requests**: expert misses over PCIe. More cache slots help directly: 5% more gave 8 requests
  10%.
- **PCIe itself**: the GPU can do 5.0 x8, but this board's slot is 4.0. On a board with 5.0 every miss would cost half.
- **Prefill**: the GEMMs take about half of a chunk's GPU time, attention and key selection a tenth at 28K tokens of
  context and a sixth at 118K. Short prompts still wait mostly for PCIe: fewer or smaller misses are what would help
  them. N-gram rows that are not in the page cache yet cost more: 2,048 tokens took 0.80 instead of 0.46 s with the bf16 table;
  reading them takes 0.24 s less [in int4](memory.md#n-gram-table-in-int4).
