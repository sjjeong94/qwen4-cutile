# Optimizations

What makes `qwen4-cutile` fast, why each piece exists, and where it lives in the code. The last
sections cover the optional settings and the ideas that were tried and dropped.

- [The problem](#the-problem)
- [Overview](#overview)
- [1. Weight placement and quantization](#1-weight-placement-and-quantization)
- [2. Expert cache](#2-expert-cache)
- [3. Decode](#3-decode)
- [4. Prefill](#4-prefill)
- [5. Attention and long contexts](#5-attention-and-long-contexts)
- [6. Host lookups](#6-host-lookups)
- [7. Scheduling and prefix caching](#7-scheduling-and-prefix-caching)
- [8. Sampling](#8-sampling)
- [9. Images](#9-images)
- [Settings and trade-offs](#settings-and-trade-offs)
- [Tried and dropped](#tried-and-dropped)
- [Where time goes now](#where-time-goes-now)

**About the numbers.** All were measured on one machine: RTX 5060 Ti 16 GB (448 GB/s), PCIe 4.0 x8
(12.6 GB/s host to GPU, measured), Core i5-14400F, 32 GB of RAM. Each compares before and after *that*
change, with the code, prompts and cache state of its time, so numbers from different sections cannot
be compared or added up. Throughput depends strongly on the prompts: they decide the expert cache's hit
rate and how many drafts are accepted.

## The problem

Qwen4-35B-A3B is 113.6 GB in bf16. The GPU has 16 GB.

| Part | Read per token | Lives in |
|---|---|---|
| Dense weights (attention, DeltaNet, hyper-connections, shared experts, LM head) | all of it, 2.4 GB in int8 | GPU |
| 10,240 routed experts (40 layers x 256), plus 256 of the MTP layer | 8 per layer, 0.52 GB in int4 | GPU cache + pinned host memory |
| Hashed n-gram table, 41 GB | 16 rows of 256 bytes | disk (checkpoint file) |
| Token embedding | 1 row | host (memory-mapped checkpoint) |

Three resources limit speed, and each optimization targets one of them:

- **GPU memory bandwidth**, for decode with few requests: a token has to read about 3 GB of weights.
- **PCIe**, for prefill and for many requests: experts missing from the GPU come over a link about 35
  times slower than GPU memory.
- **The host**, whenever the GPU waits for Python, disk reads or a synchronization.

## Overview

| Optimization | Helps | Measured effect |
|---|---|---|
| [int8 dense, int4 expert weights](#1-weight-placement-and-quantization) | everything | makes the model fit |
| [Expert GEMMs read misses from host memory](#reading-misses-in-place) | decode | step 21.6 -> 18.1 ms |
| [Less workspace, more expert slots](#trimming-the-workspace) | everything that misses experts | 8 requests: 143 -> 158 tok/s; 1 request: 101 -> 104 |
| [bf16 expert scales, in pairs](#expert-scales-in-bf16) | everything that misses experts, decode | 8 requests: 180 -> 200 tok/s; 1 request: 103 -> 109 |
| [Unused KV blocks hold experts](#kv-memory-as-expert-cache) | everything that misses experts | 8 requests: 212 -> 233 tok/s; 2 requests: 148 -> 156 |
| [Prefill workspace and saved states hold experts](#memory-that-is-only-sometimes-used) | everything that misses experts | 8 requests: 232 -> 246 tok/s; 1 request: 116 -> 120 |
| [Idle state slots hold experts](#idle-state-slots) | 1 request, short prompts | 1 request: 134 -> 136 tok/s |
| [Cache bookkeeping in arrays](#bookkeeping) | short prompts, decode | 1K prompt: 0.41 -> 0.31 s; 1 request: 110 -> 116 tok/s |
| [Expert GEMMs store the misses they read](#storing-misses-on-the-way) | decode | with the next row, 1 request: 85 -> 99 tok/s; 8 requests: 130 -> 138 |
| [Draft only what is likely](#how-many-drafts) | 1 request | see above; sampling at temperature 1: 79 -> 96 tok/s |
| [Copy in experts at their second miss](#admission-with-several-requests) | 4+ requests | +17% to +31% throughput |
| [CUDA graphs](#cuda-graphs) | decode | step 18.9 -> 14.5 ms |
| [MTP speculative decoding](#speculative-decoding-with-mtp) | up to 8 requests | 1 request: 73 -> 115 tok/s; 2 requests: 114 -> 147; [3 requests](#mtp-with-several-requests): 187 -> 230; 8: 310 -> 331 |
| [A draft model instead of the MTP](#a-draft-model-dflash2) (`--draft dflash2`) | 1 request | 1 request: 137 -> 151 tok/s, up to 40% more in math; several: about the same |
| [Drafts copied from the request's own text](#prompt-lookup) | editing and correcting text | renaming a variable in a file: 186 -> 412 tok/s; text that repeats nothing: unchanged |
| [Blocks per SM](#blocks-per-sm) | decode, prefill | 1 request: 123 -> 132 tok/s; 8 requests: 285 -> 310 |
| [Draft head over 64K tokens](#draft-head) | 1 request | about +5% to +12% for Korean, English, code and math |
| [Split-K GEMM for hyper-connections](#split-k-gemm) | decode | 31.5 -> 5.3 us per GEMM |
| [More blocks for the hyper-connection kernels](#hyper-connection-kernels) | decode | 16.1 -> 15.3 ms per one-token step |
| [Three more fused kernels](#smaller-kernel-choices) | decode | 1 request: 118 -> 121 tok/s |
| [One upload per step](#cuda-graphs), [fewer pairs to group](#grouping-by-expert) | decode | 1 request: 131.5 -> 134.5 tok/s |
| [Copy each missing expert once, some a layer ahead](#missing-experts) | prefill | 1K prompt: 0.71 -> 0.54 s; 8K prompt: 3.7 -> 3.1 s |
| [Keep only the experts a prompt uses often](#which-experts-stay-cached) | prefill, decode after it | 8K prompt: 8.5-9.1 -> 5.3-5.5 s; decode after 512 tokens: 84 -> 100 tok/s |
| [The same rows for every expert](#grouping-by-expert) | decode | 1 request: 134.5 -> 139.4 tok/s; 8 requests: 301 -> 306 |
| [int8 activations](#int8-activations) | prefill | 8K prompt: 2.8 -> 2.0 s; four int4 weights unpacked per operation: a layer's expert GEMMs 5.1 -> 4.0 ms |
| [4096-token chunks](#chunk-size) | prefill | 8K prompt: 6.1 -> 5.0 s |
| [N-gram rows read ahead](#6-host-lookups) | prefill, 1 request | 8K prompt: 5.0 -> 4.3 s; decode +3% to +6% |
| [Attention over selected keys only](#5-attention-and-long-contexts) | long contexts | 0.17 -> 0.04 ms per layer at 30K tokens |
| [Faster key selection, one mask load per tile](#selecting-the-keys) | prompts over 2K tokens | 28K prompt: 12.2 -> 11.0 s; 126K: 90.9 -> 76.8 s, decode after it: 38 -> 46 tok/s |
| [Queries that share their keys](#queries-that-share-their-keys) | prompts over 4K tokens | 28K prompt: 7.6 -> 6.2 s; 126K: 55.7 -> 34.8 s |
| [Prefix caching](#prefix-caching) | multi-turn chat | second turn over 30K tokens: 0.22 s to first token |
| [States kept inside long prompts](#long-documents) | questions about the same document | first token: 4.1 s, then 0.87 s for the second question and 0.32 s for the third |
| [More KV blocks, and host memory behind them](#kv-in-host-memory) | long conversations and documents in turns | two chats of 18,000 tokens: 2.0 -> 0.36 s to first token |
| [Decode steps during a prefill step](#decode-steps-during-a-prefill-step) | requests next to a new prompt | longest pause: 1.1 -> 0.18 s |
| [Popular experts while nothing runs](#popular-experts-while-nothing-runs) | short prompts | prompts of 100 tokens: 77 -> 75 ms to the first token |
| [Answers in the prefix cache](#answers) | multi-turn chat | first token after an answer of 300 tokens: 140 -> 59 ms; 1,200 tokens: 290 -> 86 ms |
| [Conversations replace their own entries](#which-entry-goes) | several conversations | 8 at once: 272 -> 113 ms to the first token, 260 -> 327 tok/s |
| [Shared system prompts](#shared-system-prompts) | many conversations | 2000-token system prompt: 1.45 -> 0.47 s |
| [Two-stage sampling](#8-sampling) | decode | 1.90 -> 0.26 ms per step |

## 1. Weight placement and quantization

Code: `kernels/gemm.py`, `kernels/qwen4.py`, `Weights` and `build_expert_cache` in `model/qwen4.py`.

- **Dense weights are int8** (`QWeight`): symmetric, one scale per output row and group of 128 inputs.
  In decode the GEMM kernels scale each tile to bf16 just before multiplying, so int8 halves the bytes read and
  the result matches a bf16 GEMM on the dequantized weight. Routers, norms and the n-gram (PLE)
  projections stay bf16.
- **Experts are int4** (`Q4Weight` layout, 1.62 MB each). Each group's scale minimizes the squared error
  over 13 clipping ratios, instead of coming from the largest value. That cuts the relative weight error
  from 12.1% to 10.4% at no cost at run time.
- **The int4 experts are cached on disk** (17 GB). The first start quantizes them in about 3 minutes;
  later starts only read them into pinned memory, about 16 s in all.
- **The nibble layout follows the kernel**: one byte tile holds two whole groups, one in the low and one
  in the high nibbles, so unpacking needs no interleaving.

## 2. Expert cache

Code: `ExpertStore` in `model/qwen4.py`, `moe_gate_up` and `moe_down` in `kernels/qwen4.py`.

All experts sit in pinned host memory. The GPU memory left after the dense weights, KV cache, state
slots and workspace becomes a cache of about 8,000 experts (76% of them) with LRU replacement; 2,048 of them
give way when the KV cache [needs the memory](#kv-memory-as-expert-cache), and others during
[a prefill step](#memory-that-is-only-sometimes-used).

### Reading misses in place

The expert GEMMs look up each expert's GPU slot in a table **on the device**. If it has none, the kernel
reads the weights straight from pinned host memory over PCIe.

The host therefore does not need to know the routing before a decode step runs: there is no
synchronization per layer, and a miss gives the same bits as a hit. The routing is copied back
asynchronously, and the cache is updated between steps (`maintain`; copies use a separate stream). A victim
leaves the table before its slot is overwritten, and a new expert enters it only when its copy is done,
so a kernel never sees a half-written slot.

### Trimming the workspace

GPU memory that is not set aside for something else holds experts, 1.62 MB each (1.67 at the time). These changes freed about 600 MB
for them, with bit-identical results.

- **Prefill temporaries.** A chunk's memory peak was in the MTP pass that follows it, over the same tokens. Buffers
  are now dropped as soon as the next kernel has read them: the inputs of the MTP pass, the normed residual
  streams, the outputs of the PLE layers. The expert GEMMs write their output over their gathered input
  rows. For a 4,096-token chunk the peak fell from 868 to 564 MB in the MTP pass, and from 859 to 529 MB in
  the main layers.
- **Decode graphs.** At most 32 are kept (`MAX_GRAPHS`), and their attention workspace is in the shared arena. (Only
  steps that read all keys get one: it grows with the context, and for 60K tokens it did not fit into the arena.)
  Each took about 11 MB, without a limit: a server that saw many combinations of batch size and context length
  could run out of memory (estimated, not reproduced). Now all of them take about 80 MB.
- **Reserve** (`_plan_offload_model`; since then most of it [holds experts](#memory-that-is-only-sometimes-used)): 0.3 GiB + 170 KB per token of `--max-num-batched-tokens`, instead of
  0.75 GiB + 200 KB. It is fitted to the heaviest mixes tried (a 32K prompt, 16 requests with penalties and logprobs, 16
  requests ending one by one at three lengths) with chunks of 4,096 and 8,192 tokens. After them about 290 MB
  stayed free, close to the 0.3 GiB margin (`SERVE_GPU_MARGIN_GB`), which is for other programs that use the GPU.

| Step | Slots gained | 8 requests |
|---|---|---|
| First (`7231741`) | 283 (+5%) | 143 -> 158 tok/s |
| Second, at a fixed 6,000 and 6,079 slots | 79 (+1.3%) | 153 -> 158 tok/s |

The number of slots, and with it the speed, also depends on what the desktop uses: 200 MB are 125 slots.

### Expert scales in bf16

In memory an expert's scales are bf16 instead of f32 (`pack_scales`), which makes it 3% smaller: 195 more slots.
The files on disk keep f32, and the scales are rounded while they are read (1 s more at start).

- **Quality.** Over 32,768 tokens of English, Korean and code the loss changed by +0.0012 +- 0.0013 (of 1.23), which
  cannot be told from 0. The KL divergence from f32 scales is 0.014 over 4,096 tokens; reading the same text in
  chunks of 192 instead of 256 already gives 0.009. The rounding error is at most 0.4% of a weight, next to about
  10% from int4. Outputs are not bit-identical to those with f32 scales.
- **Layout.** Loading the scales as bf16 rows made the 64-row gate/up GEMM of prefill 35% slower (3.6 -> 4.9 ms for
  256 tiles). So the scales of a byte tile's two groups share one 32-bit word: one load instead of two.
- **Load order and `occupancy`.** With the scales loaded first and `occupancy=3` instead of 4, the gate/up GEMM of a
  decode step takes 21 instead of 27 us, and none of the tile sizes got slower ([2](#blocks-per-sm) since it computes
  the shared expert as well). The down GEMM keeps 4: with 3 or 2 its
  variant that also stores misses **hangs the GPU** (cuda-tile 1.8.1, with f32 scales too).

| | `main` before | bf16 pairs |
|---|---|---|
| Expert slots | 6,437, 6,449 | 6,632, 6,644 |
| 1 request, greedy | 103.5, 103.4 tok/s | 107.9, 110.2 tok/s |
| 8 requests | 179.8, 180.1 tok/s | 200.2, 200.8 tok/s |

At a fixed 6,336 slots, 8 requests went from 173 to 182 tok/s, so about half of the gain is the kernels'.

### KV memory as expert cache

Code: `ExpertStore.lend` and `reclaim`, `Qwen4Cache.shared_layout`, `LendingPool` in `engine/prefix_cache.py`.

Most of the KV cache is unused most of the time. Its blocks and as many of the expert slots are therefore the same
memory:

- **One block is one slot.** A slot's four arrays (weights and scales of both matrices) take a block's keys, values
  and raw indexer keys of all 11 attention layers, to the byte. Only the indexer's group keys (45 KB per block)
  have memory of their own. The kernels see ordinary arrays with a larger stride between blocks, which cost no
  speed at 1, 2 and 8 requests and with 28K tokens of context.
- **Lending.** Between steps, free blocks beyond a few in hand become free expert slots.
- **Taking back.** When requests need more blocks, empty slots go first, then those of the least recently used
  experts. They leave the slot table, and the block is zeroed. Host memory has every expert, so nothing is
  written back. The longest of 43 such calls took 2.8 ms.
- **No waiting.** Table updates, zeroing and KV writes are ordered on the compute stream, and copies of experts wait
  for the kernels before them. If one of the slots that the GEMMs fill themselves
  ([below](#storing-misses-on-the-way)) has to go, another one takes its place first (`_move_spares`).
- **Free blocks are not harmless.** The bytes of an expert can be infinite numbers when read as keys or values, and
  0 * inf is NaN. So a kernel may read only blocks of its own sequence, also for keys that get no weight. (A first version
  of `_attn_prefill_sparse` read block 0 for them: long prompts got wrong answers once an expert was there.)

The GPU holds up to 7,099 experts instead of 6,587, and still 6,587 when the KV cache is full. Same output tokens in
every row:

| tok/s, decode only | Separate memory | Shared |
|---|---|---|
| 1 request | 109 | 112 |
| 2 requests | 148 | 156 |
| 4 requests | 175 | 181 |
| 8 requests | 212 | 233 |
| 8 requests, right after a 32,000-token prompt | 200, 202 | 228, 229 |

A 32,000-token prompt takes as long as before (13.5 s to the first token, 107 tok/s after it). Entries of the
[prefix cache](#prefix-caching) count as used blocks. fp8 and NVFP4 KV would fill only part of a slot and keep their own memory.

**More blocks** (`MORE_KV_BLOCKS`, `ExpertStore.share`). The table is from 512 blocks, one request of 32K tokens. An
unused block costs only its 45 KB, so by default there are now 2,048 (131,072 tokens), for conversations and documents
[in the prefix cache](#kv-in-host-memory). The additional ones take the place of 42 experts.

- They are at most 30% of the slots, and there are enough others for every step: 855 blocks with
  `--gpu-memory-utilization 0.5`.
- **The least recently used expert goes, wherever it is.** The slots that decode's GEMMs fill used to be never shared
  ones, so the experts it brought in only replaced others there. With 2,048 shared slots 5.9% of the experts that 8
  requests used were missing, with slots from everywhere 5.2%, as many as with 512 blocks.

### Memory that is only sometimes used

Code: `Workspace` in `runtime/tensor.py`, `Qwen4Model.workspace`, `_lend_workspace` in `engine/engine.py`; `_backups`
and `rollback` in `model/qwen4.py`, `delta_rule_replay` in `kernels/gdn.py`; `PrefixCache`.

- **Prefill activations** need 170 KB per token of a step, 0.7 GB for 4,096 tokens, and nothing between prefills. That
  memory is now expert slots. Before a prefill step the engine takes back as many as the step's tokens need, the least
  recently used first, and `DeviceTensor.empty` hands out parts of them. What does not fit comes from the pool as
  before; in the stress mixes everything fit. With the reserve down from 0.3 to 0.1 GiB, at least 358 MiB
  stayed free with 8,192-token chunks.
- **States saved for rejected drafts.** A verify step saved the recurrent states after every token, 32 MB per draft and
  request. Now it saves the state at its start and each token's inputs of the delta rule. After a rejection a kernel
  replays the accepted tokens, with the same bits. The state at the start goes to the state slot of a request that is
  not running: there are 16, and at most 8 requests get drafts. What is saved per draft takes 32 MB in all.
- **Prefix snapshots** (`--prefix-cache-slots`, 33 MB each) lie in pinned host memory. They are read once per
  conversation turn, over PCIe in 2.6 ms.

| | Before | After |
|---|---|---|
| Experts on the GPU | 7,099 | 7,609 |
| 1 request, greedy | 115.6 tok/s | 120.0 tok/s |
| 8 requests | 231.5 tok/s | 246.1 tok/s |

Same output tokens in every row.

### Idle state slots

Code: `Qwen4Cache.state_layout`, `lend_states` and `reclaim_states` in `ExpertStore`, `_share_states` in `engine/engine.py`.

There are 16 slots of 33 MB for DeltaNet states, and a request uses 3 at most: its own, one for the state before its
drafts, and one for the copy that [the next turn](#answers) starts from. The others hold experts.

- **Layout.** A layer's recurrent matrix (1 MB) is as large as the weights of gate and up of one expert, and as those of
  down of two in slots next to each other. So the 30 matrices of a state slot take the place of 20 experts, all but their
  scales. The convolution states (1.6 MB) keep memory of their own.
- **Between steps** the engine keeps 3 state slots for each request that runs or waits, and lends the rest. When it takes
  some back, their experts move to the slots of less recently used ones.
- With 6 and more requests none are left to lend, and the speed is as before.

| | Before | Now |
|---|---|---|
| Expert slots, those of states included | 7,707 | 8,017 |
| 1 request, greedy: first, second pass over 12 prompts | 134.0, 135.1 tok/s | 136.0, 137.2 tok/s |
| Experts missing per step | 26.8, 25.0 | 23.6, 21.9 |

Same output tokens. (Old and new code in turns, twice each: the runs of either agree within 0.2 tok/s. Single runs of
`bench/run.py` differ by more than this gain.)

### Less GPU memory

Code: `Engine._memory_limits`, `free_memory` in `runtime/device.py`, `ExpertStore.slots_in`.

Without an option the server takes all free GPU memory but 0.3 GiB. `--gpu-memory-utilization 0.5` is the most it may use
in all, here half of the GPU's memory. What other programs use does not count. Everything but the expert cache keeps its
size, so there are fewer experts on the GPU and more reads over PCIe. The host still needs ~18 GB of RAM.

| `--gpu-memory-utilization` | not given | 0.75 | 0.5 | 0.375 |
|---|---|---|---|---|
| Most memory used (limit), MiB | 15,440 | 11,786 (11,887) | 7,818 (7,925) | 5,866 (5,944) |
| Experts on the GPU | 7,767 (74%) | 5,412 (52%) | 2,851 (27%) | 1,570 (15%) |
| 1 request, greedy, tok/s | 135 | 115 | 77 | 43 |
| 2 requests | 194 | 141 | 60 | 39 |
| 8 requests | 303 | 116 | 54 | 40 |
| Time to first token, 1,024 tokens | 0.27 s | 0.48 s | 0.89 s | 1.05 s |
| 8,188 tokens | 1.71 s | 2.27 s | 3.13 s | 3.35 s |
| 32,068 tokens | 7.5 s | 9.9 s | 13.3 s | 13.7 s |

- **The output is the same**: the same tokens in every row, and the same log probabilities to the last bit for prompts of
  30 to 12,000 tokens at 0.5 and without a limit.
- **Several requests** need more different experts per step than fit into a small cache, and at 0.5 they are slower
  together than one alone. Drafts made it worse (2 requests: 71 tok/s without them), so now they get only
  [almost certain ones](#drafts-with-a-small-expert-cache). Letting requests wait helps too, but then the last ones wait
  long for their first token: with `--max-num-seqs 2 --spec-max-batch 1` 8 requests had 66 instead of 54 tok/s.
- **What counts** is what `nvidia-smi` shows for the process: the memory pool, and up to 206 MiB outside of it (the CUDA
  context, the kernels' code, graphs), for which 256 MiB are set aside.
- **The least** is what any step may need at once: 512 slots that the KV cache may take back, 430 for the temporaries of
  a prefill step, and 576 for decode steps and copies under way. That is 0.37 of this GPU. With less the server does not
  start, and says how much is missing. At 0.371 the heaviest mixes (16 requests at once with prompts of 1 to 4,097 tokens,
  4 with 5,000, one with 32,000) ran within the limit.
- **Longer contexts** need more memory for keys and values. `--max-model-len 131072` works from 0.54 on, and with
  `--kv-offload` also at 0.5: a prompt of 56,000 tokens takes 29 s to the first token there, then 55 tok/s.

### Bookkeeping

Code: `ExpertStore._init_table`, `maintain`, `ensure`; `Readback` in `model/qwen4.py`; `DeviceTensor.copy_from_host`.

- **Arrays instead of dicts.** Which slot holds what, and when it was last used, are numpy arrays, so `maintain`,
  admission and the choice of victims work on whole steps at once. `maintain` runs while the GPU computes the first
  draft.
- **The routing of a prefill layer** is copied to pinned memory right after the router and awaited by its own event. It
  is sorted by expert with a radix sort of bytes.
- **`copy_batch`** starts all copies of a group of experts with one call.
- **Uploads up to 1 MB go in pieces of 64 KB.** The driver puts copies this small into the command stream. Larger ones
  use a copy engine, where they queued behind the expert copies: a 512-token prompt took 13% longer.

Together 110.1 -> 115.6 tok/s with one request, 221 -> 232 with 8; time to first token 0.41 -> 0.31 s at 1,024
tokens and 2.03 -> 1.88 s at 8,188. Same output tokens.

### Storing misses on the way

Code: `moe_fill_plan` and the `KEEP` variants in `kernels/qwen4.py`; `spare` in `ExpertStore`.

A missed expert used to cross PCIe twice: the GEMMs read it in place, and then it was copied in for later
steps, which slowed down the reads of the next step. One miss cost 0.25 ms, twice the 0.13 ms its bytes
take. Now the GEMMs also store the tiles they read from host memory in a spare GPU slot.

- Every layer has 4 spare slots (`SPARE`, 160 in all). A small kernel assigns them to the layer's misses on the
  device, so there is still no synchronization.
- It records which expert went where. The host reads that back with the routing, enters the experts in the
  cache, and empties other slots for the next step.
- Misses beyond the 4th of a layer, and the MTP layer's, are copied in as described below.

### Admission with several requests

This is about the misses that found no spare slot. They have crossed PCIe once, so copying one into the cache pays off only if it is used
again before it is evicted. With many requests most are not, and the copies slow down the next step's
reads.

A step of 4 or more requests (`FILTER_SEQS`) therefore copies in only experts that were also missed in
one of the 4 steps before it (`ADMIT_WINDOW`). Smaller steps copy in every miss.

| Requests | All misses | Filtered |
|---|---|---|
| 4 | 117 tok/s | 136 tok/s |
| 8 | 135 tok/s | 164 tok/s |
| 16 | 145 tok/s | 173 tok/s |
| 16, same prompts repeated | 294 tok/s | 385 tok/s |

Measured before the GEMMs stored misses themselves. New prompts from mixed topics, except in the last row. The first three rows used a window of 8 steps; 4
was another 2-4% faster with 8 and 16 requests and equal with 4. The last row used 4.

### Grouping by expert

- **Prefill**: rows are grouped by expert on the host and padded to whole row tiles, so an expert's
  weights are read once per tile and not once per token.
- **Decode steps with several tokens**: `moe_align_decode` does the grouping on the GPU, without a
  synchronization. A 3-token verify step has 24 (token, expert) pairs but only about 17 distinct experts
  per layer. The kernel compares every pair with every other: 64 pairs suffice for up to 8 tokens and take 6.3 us
  per layer, 128 took 9.5.
- **Every expert reads the same rows in decode.** A step has at most 16 tokens, and an expert's tile has 16 rows. So all
  experts multiply the rows of all tokens, and each token picks the results of its own. A kernel per layer used to
  gather a tile of rows for each expert first. Same bits: `bench/run.py` gives the same tokens, with 134.5 -> 139.4 tok/s for
  one request, 197 -> 200 for 2 and 301 -> 306 for 8 (single runs, which differ by up to 3%).

## 3. Decode

### CUDA graphs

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

### Speculative decoding with MTP

Code: `mtp_step` and `rollback` in `model/qwen4.py`, `_draft` in `engine/engine.py`.

The checkpoint's multi-token prediction layer drafts up to 3 tokens per step (the second and third from
its own output). The main model verifies them together with the last token in one step.

- **Every draft is verified**, so MTP changes speed and not the sampled tokens.
- **Rollback is cheap**: a verify step saves what the recurrent states need to be
  [recomputed](#memory-that-is-only-sometimes-used) up to the last accepted token, with one small kernel per layer.
- **With up to 8 requests**, and never more than 16 tokens in a step ([below](#mtp-with-several-requests)).
- The MTP layer's experts share the expert cache, so they leave it when MTP is not used.

| One request, greedy | tok/s |
|---|---|
| No MTP | 73 |
| 1 draft | 104 |
| 2 drafts | 115 |

#### How many drafts

Code: `DRAFT_MIN_P` in `engine/engine.py`.

A rejected draft is not free: verifying it costs 4-5 ms, much of it for experts that are not cached. The MTP
layer knows when it is guessing. With 2 drafts always, pairs it gave a probability below 0.5 were 38% of
all, and both drafts were right in about 10% of those; above 0.98, in 87%. So a draft is verified only if
the MTP gives it and the drafts before it together at least 0.3 (first), 0.5 (second) or 0.8 (third).

| 18 new prompts from mixed topics, 150 tokens each | Always 2 drafts, misses copied | Up to 3 drafts, misses stored |
|---|---|---|
| One request, greedy | 84-87 tok/s | 99-100 tok/s |
| One request, temperature 1, top-p 0.95, top-k 20 | 79 tok/s | 96 tok/s |
| Accepted drafts | 59% | 70% |
| 8 requests at once (no MTP) | 126-131 tok/s | 135-139 tok/s |

The output tokens were the same in all 18 prompts, greedy and sampled. New prompts miss the cache more than the
repeated ones behind the 115 tok/s above.

#### Drafts with a small expert cache

Code: `DRAFT_SLOTS` in `model/qwen4.py`, `SURE_P` in `engine/engine.py`.

With [less GPU memory](#less-gpu-memory) the experts of one request's drafts push out those that the next tokens of the
others need. 2 requests gain from drafts with 3,700 expert slots and more, 3 or 4 with 5,700, and 5 to 8 with 6,500. With
fewer slots each gets one draft at most, and only if its probability is at least 0.9: of those 86% were right, but only
55% of the ones between 0.8 and 0.9. [Copies](#prompt-lookup) are verified as before.

| tok/s, estimated from a replay of recorded routing | All drafts | None | Almost certain ones |
|---|---|---|---|
| 2,851 expert slots (`--gpu-memory-utilization 0.5`), 2 requests | 63 | 69 | 66 |
| - 4 requests | 63 | 69 | 66 |
| - 8 requests | 64 | 61 | 65 |
| 4,100 slots, 4 requests | 98 | 107 | 103 |
| 5,412 slots (0.75), 8 requests | 151 | 155 | 155 |

In the first row 60 (all drafts) and 71 tok/s (none) were measured. Without the MTP there would be no copies either.

Measured since, all drafts -> almost certain ones: at 0.5 60 -> 65 tok/s with 2 requests and 57 -> 59 with 8, at 0.75 127 ->
128 and 123 -> 130. (Decode only, on 6 to 8 prompts, so not to be compared with [the table above](#less-gpu-memory).)

#### MTP with several requests

Code: `_max_drafts` and `_room` in `engine/engine.py`, `decode_tokens` in `model/qwen4.py`.

For some time only 1 or 2 requests got drafts: 4 were slower with them (168 vs 176 tok/s). Every request that verified
drafts took memory from the expert cache, every combination of draft counts needed a graph of its own, and steps of more
than 16 tokens leave the decode path. Now the states are saved [in free slots](#memory-that-is-only-sometimes-used), a
[graph](#cuda-graphs) serves all combinations of a size, and a step gets as many drafts as fit into 16 tokens, at most 8
in all (`MAX_DRAFTS`): one for each of 8 requests, two for each of 4, up to three for 1 or 2.

| tok/s, decode only | Drafts for 1 or 2 requests | For up to 8 |
|---|---|---|
| 1 request | 132 | 132 |
| 2 requests | 171 | 181 |
| 3 requests | 187 | 230 |
| 4 requests | 225 | 261 |
| 8 requests | 310 | 331 |

The output tokens are the same in every row, and there are more expert slots than before (7,767 instead of 7,742). With
3 to 5 requests, a draft more or less for each changes the speed by less than 3%.

### A draft model: DFlash2

Code: `model/dflash2.py`, `kernels/dflash2.py`, `_draft_block` in `engine/engine.py`. Off by default: `--draft dflash2`.

[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (0.79 GB,
`scripts/download_model.py qwen4-35b-a3b-dflash2`) takes the place of the MTP. Its 5 dense layers draft up to 7 tokens in one
pass, where the MTP needs one for each. They are verified in the same way, so the output stays the same.

| tok/s, decode only, temperature 1 | MTP | DFlash2 |
|---|---|---|
| 1 request, 12 prompts with reasoning (two runs) | 138, 136 | 151, 151 |
| - of them: solving a cubic equation | 187 | 270 |
| - a recipe in Korean | 136 | 131 |
| 2 requests | 239 | 239 |
| 4 requests | 290 | 306 |
| 8 requests | 412 | 414 |

(The prompts were repeated, so more experts were cached than with new ones: compare only within the table.) The fixed prompts of
`bench/run.py`: 135 -> 147 tok/s, sampled 132 -> 144, 8 requests 289 -> 294. The time to the first token is the same within 6%.

- **Few drafts are verified**, for the same reason as [with the MTP](#how-many-drafts): only while their probability together is
  at least 0.3, which are 2.3 of 7 per step. All 7 gave 2.32 instead of 2.17 tokens per step, but 128 tok/s (in a trial with
  drafts computed beforehand, where 0.3 gave 154).
- **Its context** is made of the main model's hidden states, the inputs of the attention in layers 20, 24, 28, 32 and 36. Each
  step projects and adds them up as it goes, also in the [graphs](#cuda-graphs). The draft model keeps keys and values for the
  last 2,048 tokens of 8 requests.
- **After a prefix cache hit** it knows only the tokens since then, as its context is not in the cache. A request beyond the 8th
  has none until another one ends. Both can only lower the number of accepted drafts.
- **One graph for all passes**: up to 16 rows, whatever requests they belong to. Later tokens of a block do not change earlier
  ones, so with more requests the blocks are shorter.
- **The last choice is made on the host**: 16 candidates per token from the [draft head](#draft-head), scored with tables that
  stay in RAM (0.25 GB).
- **Memory**: about 130 expert slots less than with the MTP (7,809 and 7,937).

#### Fine-tuned draft models

Three public models were fine-tuned from this one, directly or in turn. They have the same configuration, so
`EngineConfig(draft_model_dir=...)` takes them as they are. None is faster here:

| One request, temperature 1 | tok/s | Tokens per step | Verified drafts per step | Accepted per step if all 7 were verified |
|---|---|---|---|---|
| RadixArk, the one in use (two runs) | 132, 138 | 2.16 | 2.52 | 1.29 |
| [KyokoTanaami](https://huggingface.co/KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2) | 128 | 2.17 | 2.93 | 1.26 |
| [dari-ai](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) | 128 | 2.13 | 2.27 | 1.25 |
| [incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | 126 | 2.20 | 3.00 | 1.28 |
| MTP | 128 | 2.02 | 1.65 | |

(18 prompts, 9 of them Korean, with and without reasoning, 200 tokens each. Every row has the same output tokens. The two runs
of the same model differ by 4.6%, so a few percent less are not certain, but there is no gain.)

- **Another threshold would not help**: the last column does not depend on `DFLASH2_MIN_P`, and none is above 1.29.
- **More drafts cost time**: about 1 to 2 ms of a step for each. incoai's 1.6% more tokens per step do not pay for them.
- **Not measured: agents and tool calls**, which dari-ai trained for. Its model card gives 5.58 instead of 3.41 accepted drafts
  for agent turns, but 2.79 instead of 2.73 for chat.

How often the first draft is right, against a perfect drafter that always proposes the main model's most likely token (a
ceiling that no small model reaches), in answers without reasoning:

| | This model | Ceiling |
|---|---|---|
| Korean | 38% | 86% |
| English | 61% | 88% |
| Code | 75% | 95% |
| Math | 79% | 96% |

Korean has the most room: fine-tuning on it made 1 to 4 requests [6 to 8% faster](training.md#results). With that
model DFlash2 is faster than the MTP with 1 or 2 requests in Korean too, [but not with 8](training.md#against-the-mtp).

### Prompt lookup

Code: `engine/prompt_lookup.py`, `_copies` and `_draft` in `engine/engine.py`. Off with `--no-prompt-lookup`.

Edited code, corrected documents and quotes repeat long parts of the request's own text. If its last 8 tokens or more
occurred before, in the prompt or in the output, the tokens that followed there are drafts for the next step: as many
as [fit](#mtp-with-several-requests), 15 for one request and 7 for each of two, or half of that after a short match.

- **The MTP has a say.** A copy is used only if it starts with the token that the MTP drafts. So text that repeats
  nothing is as fast as without copies.
- **Copies are verified like any draft**, so the output tokens stay the same: also with sampling, penalties, several
  requests, and past the length at which attention becomes [sparse](#5-attention-and-long-contexts).
- **The search** compares a hash of 8 tokens at every position of the text, then up to 32 tokens at the latest 64
  places that match, and takes the longest match.

| One request, greedy, tok/s | MTP only | With copies |
|---|---|---|
| Rename a variable in a Python file | 186 | 412 |
| Add docstrings to the file | 178 | 366 |
| Write a change to it as a diff | 172 | 257 |
| Correct the spelling of a text | 192 | 429 |
| Quote the statements about a subject | 145 | 153 |
| Summarize a text | 160 | 168 |
| Turn a list into JSON | 209 | 208 |
| Questions, English | 112 | 112 |
| Questions, Korean | 139 | 140 |

Renaming in a file of 4,500 tokens: 202 -> 481 tok/s (without any drafts 91). Renaming at temperature 1: 208 -> 501.
Renaming and correcting a text at the same time: 290 -> 455; with two plain questions next to them: 239 -> 247.

### Draft head

Code: `engine/draft_head.py`, `_head_for` in `engine/engine.py`.

The LM head over all 248K tokens takes 1.33 ms, and with 2 drafts a step ran it three times. Drafts are
verified by the full head, so the MTP layer uses a copy with only 65,536 rows (0.38 ms, 138 MB): the
special tokens, every Hangul token, 12,288 tokens with Chinese characters or kana, and the most common
Latin, digit and symbol tokens. A token it lacks is never drafted; the output stays the same.

If more than 6 of a request's last 32 tokens are missing from the subset, it drafts with the full head.

| One request, greedy | Full head | Subset | Output tokens missing from the subset |
|---|---|---|---|
| Korean | 107 tok/s | 120 tok/s | 1% |
| Code | 133 tok/s | 143-148 tok/s | 5% |
| Math | 145 tok/s | 156 tok/s | 4% |
| Chinese | 131 tok/s | 132 tok/s | 11% |
| Japanese | 100 tok/s | 101 tok/s | 26% |
| Russian | 114 tok/s | 113 tok/s | 65%, full head for nearly all steps |

Without the Chinese and Japanese tokens, always drafting from the subset took Chinese to 88 tok/s.

### Output vocabulary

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
- **The draft head needs no copy.** The rows of the [draft head](#draft-head) come first, so it is the first 65,536 rows of
  the model's head instead of 138 MB of its own: 86 more expert slots. Median of three runs each, with the same greedy
  output: 8 requests 227.7 -> 235.1 tok/s (5% fewer misses), 1 request 131.8 -> 133.0 (4% fewer), 2 requests 180.7 -> 182.1.
- **Asked for Chinese, the model does not refuse.** It answers in another language or leaves words out.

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
[hang the GPU](#expert-scales-in-bf16), so try a new one with a time limit.

### Compiling at start

cuTile compiles a kernel for each set of constants at its first use and keeps it on disk. After an install or a
kernel change, the first requests paid for that: 7 s for a 100-token prompt, 8 s for one of 3,000 tokens, up to 25 s
over a mix of requests. The warm-up now runs a prompt of each size class (`_warmup_sizes`), and the same mix
compiles nothing.

- The first start takes longer: 93 s of warm-up instead of 44. Later starts: 5 s instead of 2.
- The key selection is one kernel for every context length. It used to be one per 1,024 tokens, compiled ahead for
  the whole context.

## 4. Prefill

### Chunk size

A prefill step processes up to 4,096 tokens (`--max-num-batched-tokens`). Larger chunks put more tokens
on each expert, so an uncached expert crosses PCIe fewer times per prompt. The costs are about 240 fewer
expert slots (more workspace), and that new requests wait longer for the step of another prompt.

### Int8 activations

Code: `A8_ROWS` and `quantize_act` in `kernels/gemm.py`, `_moe_gate_up_a8w4` and `_moe_down_a8w4` in `kernels/qwen4.py`.

The GPU's tensor cores multiply int8 several times faster than bf16. A prefill GEMM works on many tokens per weight and is
bound by the multiplication, so prefill steps round the activations to int8 as well: one scale per row and group of
128 values. Weights stay as they are. Decode steps are bound by reading the weights, and only one of their GEMMs does it ([below](#int8-activations-in-decode)).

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

Of 240 numbers hidden in [long documents](#similar-facts-in-long-documents) (72K to 104K tokens) it finds 215, with
`int8` 209: 10 fixed, 4 broken.

4-bit activations (NVFP4: E2M1 values, a scale per 16) make the gate/up GEMM twice as fast again, 0.49 ms, but cost
quality: KL 0.026 in English, 0.023 in code and 0.100 in Korean, where int8 had 0.010, 0.010 and 0.027 (a smaller test of
an earlier version, 1,280 positions each). The idea of quantized activations in prefill is from [Basalt](https://github.com/jesdga95/basalt), which uses that
format.

### int8 activations in decode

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

### Missing experts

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

### Which experts stay cached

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

### Popular experts while nothing runs

Code: `fill` in `ExpertStore`, `_idle` in `engine/engine.py`.

After a request the cache holds the experts of its topic, and the next prompt may have another one. So while there are no
requests, up to 256 experts (`FILL`) that the last 100 or so requests used most are copied in, in the place of those
that they used least. This takes 35 ms, in pieces of 4 ms, so that a new request never waits longer than that.

| Experts missing, mean of 70 chats about mixed topics (simulated on recorded routing) | Before | Now |
|---|---|---|
| First step of a prompt of up to 200 tokens | 224 | 128 |
| First step of a longer prompt | 1,298 | 1,246 |
| Each of the first 10 decode steps | 17.8 | 17.1 |
| Each later decode step | 11.2 | 11.1 |

A miss of the first step costs about 0.13 ms, so that would be 13 ms. Measured it is 2: prompts of 100 tokens about 20
topics, 0.12 s after the last answer, had 100 instead of 128 misses in their first step, and their first token came after
75.5 instead of 77.4 ms (paired difference 1.9 +- 0.5 ms). The recorded chats missed more to begin with.

More copies are not better: they push out what the last conversation needs for its next turn.

### Gated DeltaNet in chunks

Code: `delta_rule_chunked` in `kernels/gdn.py`.

The recurrence is sequential by definition. Prefill rewrites it over 64-token chunks in three passes:
everything that does not depend on the state (parallel), the state chain (serial, but only a few matrix
products per chunk), and the outputs (parallel). The 64x64 triangular inverse in the first pass is built
from 16x16 blocks, which leaves 15 dependent steps instead of 63.

## 5. Attention and long contexts

Code: `kernels/indexer.py`, `kernels/attention.py`.

Past 2,051 tokens the model's own indexer lets a query attend to only 512 groups of 4 keys, plus its
incomplete group.

- **Decode gathers only the selected keys** (`attention_decode_sparse`). The selection is spread over
  nearly all KV blocks, so skipping unselected blocks saved nothing; reading a list of keys did. One
  token at 30K context: 0.17 -> 0.04 ms per layer.
- **In prefill, 4 neighbouring queries share the keys that any of them selected**
  ([below](#queries-that-share-their-keys)). Before the selection starts, 32 queries at a time read all keys.
- **Prefill scores are GEMMs** over 32 queries x 64 groups instead of per-token kernels. A 2048-token
  chunk at 30K context: 36 -> 7.8 ms per layer, selection included.
- **No sort**: the 512th best score is searched on the scores' bits ([below](#selecting-the-keys)).
- **Short contexts skip the selection**; only the indexer keys are stored.

### Selecting the keys

In long prompts, two kernels spent most of their time on the selection rather than on attention:

- **Finding the 512th best score** (`_indexer_select`) bisected the 31 bits of the score and read all scores of
  the token 33 times. In real prompts the threshold lies within about two octaves of the largest score, so the
  search starts there and counts 8 thresholds per pass. When at most 1,024 groups are left, they are gathered
  and searched alone: about 4 passes. Same groups, ties included; if ties leave more, it works as before.
- **The mask of prefill attention** was gathered per (query, key) and took 45% of the kernel. One load per tile instead
  made attention over a 28K prompt 1.90 instead of 2.36 s. (That kernel has made way for the one
  [below](#queries-that-share-their-keys).)
- **Scores of 1,024 tokens at a time** (`mask_parts` in `model/batch.py`), as fast as 4,096 at once with a
  quarter of the memory: 134 MB instead of 537 MB at 128K tokens. The memory plan now counts what grows
  with `--max-model-len`.

| | Before | Now |
|---|---|---|
| Selection for 4,096 tokens at 28K tokens, per layer | 15.6 ms | 4.2 ms |
| The same at 123K tokens | 71.4 ms | 16.0 ms |
| 28K prompt, time to first token | 12.2 s | 11.0 s |
| 62K prompt | 33.9 s | 29.6 s |
| 126K prompt | 90.9 s | 76.8 s |
| Decode after the 126K prompt | 38 tok/s | 46 tok/s |
| Lowest free GPU memory after it | 60 MiB | 640 MiB |

(62K and 126K with `--max-model-len 131072`.) The output tokens are the same as before, and a number hidden in the
text was found at every length.

Two results against larger changes. Leaving out the softmax's exponentials altogether, which is what
FlashAttention-4 speeds up on data center GPUs, makes `_attn_prefill` 0.6% faster. FlashAttention-4 itself (4.0.0b45)
takes 11.8 ms for 2,048 queries over 26K keys without a mask, `_attn_prefill` 12.5 ms.

### Queries that share their keys

Code: `_shared_keys` and `_attn_prefill_sparse` in `kernels/attention.py`.

Attention is fast when many queries use each key that is read. Prefill used to compute 32 neighbouring queries at a time
and to skip slices of 32 keys that none of them selected. But every query selects its own 512 groups, so a tile of 32
read more and more: 6 times the keys of one query at 12K tokens of context, 11.5 times at 61K.

Now a block has 4 queries, with all 8 heads that use the same keys. Together 4 queries select 1.6 to 1.9 times the
groups of one, however long the context is. A small kernel first lists these groups, with a bit for each (query, key).

| Attention over 4,096 tokens (10 layers) | Before | Now |
|---|---|---|
| after 4K tokens of context | 147 ms | 82 ms |
| 12K | 305 ms | 90 ms |
| 28K | 433 ms | 89 ms |
| 61K | 709 ms | 107 ms |
| 118K | 1,064 ms | 118 ms |

| Time to first token | Before | Now |
|---|---|---|
| 8,188 tokens | 1.79 s | 1.71 s |
| 16,000 | 3.85 s | 3.46 s |
| 28,000 | 7.58 s | 6.18 s |
| 126,000 (`--max-model-len 131072`) | 55.7 s | 34.8 s |
| 250,000 (`--kv-offload --max-model-len 262144`) | 178 s | 110 s |

- **A tile load per group.** An earlier attempt with a list of keys gathered them row by row, which took three times as
  long, and was dropped.
- **8 blocks per SM**: 93 ms per 4,096 tokens at 28K, with 4 blocks 166. The kernel for 32 queries is fastest with 2.
- **NVFP4 is unpacked for 8 groups at once**: 163 ms, one group at a time 278.
- 2 or 8 queries per block and 4 or 16 groups per tile were slower.
- **Which tiles**: all with a query that sees a selection, from 2,052 tokens on. Up to 3K tokens both ways take the same time.

The sums are rounded in another order, so the output is not bit-identical. The likelihood of the next token stays the
same, and the distributions move less than with prompt chunks of 2,048 instead of 4,096 tokens (28K tokens, 1,536
positions each):

| | Loss (NLL) | KL divergence | KL of the other chunk size |
|---|---|---|---|
| English | 1.081 (+0.001 +- 0.004) | 0.010 | 0.013 |
| Code | 0.753 (-0.003 +- 0.003) | 0.006 | 0.009 |
| Korean | 3.188 (-0.002 +- 0.005) | 0.011 | 0.015 |

Numbers hidden in long documents are found as often: 114 of 120 in English at 100K tokens (before 112), 103 of 120 in
Korean at 72K (103), and 33 of 40 at 250K (34).

### Contexts beyond the GPU

Code: `HostTier` in `model/qwen4.py`, `TieredPool` in `engine/prefix_cache.py`. Off by default.

With `--kv-offload`, requests longer than half of the GPU's KV blocks (16K of 32K tokens) keep their keys and
values in pinned host memory, in fp8 (or [NVFP4](#kv-cache-in-4-bits)). Shorter ones stay on the GPU in bf16 as before, and go to the host only when
the GPU's blocks run out.

- **Decode reads the host blocks in place.** It needs 2,048 selected keys per layer, 1 MB over PCIe.
- **Prefill copies a layer's blocks to a staging buffer** on the GPU before its attention, since a chunk's queries
  together select most of the groups. The buffer holds one layer: 0.54 GB at 512K tokens.
- **The indexer's group keys stay on the GPU** (0.37 GB at 512K tokens): every token is scored against all of them.
- **Masks and scores of at most 128 MB each**: longer contexts take fewer tokens at a time.

Measured with documents of this length in which 40 numbers were hidden, asked for one by one:

| | 250K tokens (`--max-model-len 262144`) | 510K tokens (`524288`) |
|---|---|---|
| Time to first token | 110 s | 260 s |
| Asked again (prefix cache) | 0.3 s | 0.6 s |
| Decode | 58 tok/s | 56 tok/s |
| Numbers found | 33 of 40 | 35 of 40 |
| Host memory for KV | 3.7 GB | 7.4 GB |
| Expert slots (7,767 by default) | 7,323 | 7,043 |

Keeping the blocks on the host cost 11% of the time to the first token and 14% of the decode speed at 126K tokens
(fp8 in both places, same output tokens). Since then everything but the copies got faster: 126K tokens take 44 s, and
35 s with the blocks on the GPU in bf16. The misses are mostly numbers of a similarly named object; at 97K tokens
bf16 on the GPU misses some as well (131 of 144 found, fp8 133).

fp8 against bf16, both on the GPU, in Korean (an encyclopedia and novels): 101 and 102 of 120 numbers found in
documents of 72K tokens. The likelihood of the next token is the same within the error at 28K and 64K tokens
(2.863 +- 0.006 and 2.867 at 64K), and the distributions differ about as much as those of bf16 with prompt chunks of
2,048 instead of 4,096 tokens (KL 0.020 and 0.019).

Other requests run in between, see [Long prompts next to other requests](#long-prompts-next-to-other-requests).

### KV cache in 4 bits

Code: `_nvfp4_pack` and `_nvfp4_unpack` in `kernels/attention.py`. Off by default: `--kv-cache-dtype nvfp4`.

Keys and values as vLLM can store them for this model: 4-bit floats (e2m1) with an fp8 scale per 16 values, 4.5 bits
per value. With the indexer's keys, which stay bf16, a block takes 38% of a bf16 block (fp8: 57%). `--kv-offload`
then uses the format on the host too, which takes 4.8 instead of 7.4 GB at 512K tokens (computed from the block size).

Loss and KL divergence against a bf16 KV cache over 20K tokens per language, 2,560 positions each. The first row
shows what rounding alone does: the same model with prompt chunks of 512 instead of 1,024 tokens.

| | English | Code | Korean |
|---|---|---|---|
| bf16, chunks of 512 | -0.003 +- 0.003, KL 0.010 | -0.007 +- 0.003, KL 0.011 | -0.005 +- 0.006, KL 0.028 |
| fp8 | +0.001 +- 0.003, KL 0.010 | -0.003 +- 0.004, KL 0.013 | +0.002 +- 0.007, KL 0.029 |
| NVFP4 | +0.001 +- 0.004, KL 0.016 | -0.001 +- 0.005, KL 0.021 | +0.008 +- 0.008, KL 0.044 |

Of 120 [similar facts](#similar-facts-in-long-documents) in two English documents (about 100K tokens) NVFP4 found 112,
like bf16; of 120 in two Korean ones (72K) 100, bf16 103 (2 fixed, 5 broken).

It is not faster. Unpacking makes prefill attention slower (4,096 tokens at 28K of context: 0.16 s, bf16 0.09 s, fp8
0.10 s), and only bf16 blocks [hold experts](#kv-memory-as-expert-cache) while they are free.

### Similar facts in long documents

Asked for one of 60 nearly identical notes ("the access code of the red gate is ...") in a long document, the model
sometimes answers with the number of another note, nearly always one that shares the color or the object. Four
documents, two in Korean (72K tokens) and two in English (about 100K), 60 questions each.

It is not the quantization, nor the indexer's selection. Changes against the default (210 of 240 right):

| | Right | Fixed | Broken |
|---|---|---|---|
| Experts in bf16 (the checkpoint's) instead of int4 | 213 of 240 | 11 | 8 |
| All weights in bf16 | 156 of 180 (default: 154) | 8 | 6 |
| Attention to all keys, without the selection | 212 of 240 | 15 | 13 |

How the question is asked does matter:

| | Right | Fixed | Broken | Tokens per answer (median) |
|---|---|---|---|---|
| "Answer with the number only", no reasoning | 209 of 240 | | | 6 |
| "First copy the sentence that states it word for word", no reasoning | 219 of 240 | 16 | 6 | 27-42 |
| `"reasoning_effort": "low"` | 224 of 240 | 22 | 7 | 28-116 |

`high` was no better than `low` (106 and 108 of 120, on the two harder documents). Keep one setting per document: its
text comes first in the prompt, so another setting computes the document again instead of using the prefix cache.

The KV cache is paged in blocks of 64 tokens and shared by all requests. When it runs out, the KV of cached
prefixes goes to [host memory](#kv-in-host-memory) first. Then the youngest request is preempted; later it goes on from
its last whole block.

## 6. Host lookups

Code: `RowReader`, `read_ahead`, `_ngram_lookup` in `model/qwen4.py`.

Every token needs 16 rows of 256 bytes from the 41 GB n-gram table, at effectively random positions.

- **Reading without page faults.** Through a memory map each row was a page fault that also read 128 KB
  ahead, about 0.3 ms per row. `RowReader` turns readahead off, asks the kernel for all rows at once
  (`POSIX_FADV_WILLNEED`, which does not wait for the data), then reads them on one thread. Rows that
  occur several times in a step are read once.

  | Rows | 32 threads: disk / page cache | Now: disk / page cache |
  |---|---|---|
  | 16 (one token) | 1.6 / 0.8 ms | 0.5 / 0.1 ms |
  | 32,768 | 642 / 473 ms | 480 / 42 ms |

- **Prefill reads the next chunk ahead** on a background thread while the GPU works on the current one.
- **Decode reads ahead during MTP.** The rows of the last token and of the first draft are read right
  after an MTP pass is launched, when the engine would only wait for the GPU.
- **Read-ahead cannot change results.** Rows are matched by token content, so a reused slot or a
  different next step falls back to a normal read.

One request with MTP, rows on disk: 112 -> 119 tok/s; in the page cache: 117 -> 121 tok/s.

## 7. Scheduling and prefix caching

Code: `engine/engine.py`, `engine/prefix_cache.py`.

### Continuous batching

All requests that decode share a step, prefill chunks of any requests share one, and new requests join between steps.

### Decode steps during a prefill step

Code: `_step`, `_decode_between` and `_blocks_for_between` in `engine/engine.py`, `between` in `Qwen4Model.step`,
`settle` in `ExpertStore`.

A step is one pass over all layers. While one computed a chunk of 4,096 tokens, all other requests waited: 1.1 s, and 2 s
and more in long contexts. Now they have steps of their own, one before the chunk and then one about every 80 ms
(`PAUSE`) between two of its layers.

- **The host launches prefill layer by layer** anyway, as it reads each layer's routing. A decode step is another
  CUDA graph on the same stream, so nothing has to be saved or restored.
- **The expert cache** stays in use by both. Between two layers the table is that of the layer before, whose experts are
  in place. An expert that was copied ahead for a later layer is not in the table yet; if a decode step needs it too, its
  GEMMs store it a second time, and the layer gives one of the two slots back. Decode copies nothing else in the
  meantime: the prompt's copies need PCIe.
- **KV blocks** cannot be taken back from the expert cache in the middle of a prefill step. So the decoding requests get
  blocks for their next tokens before it starts (640 tokens, all requests together). One that uses them up waits for the
  next step.
- **Their time counts**: after a chunk of a [long prompt](#long-prompts-next-to-other-requests) the others get less time
  for themselves, by as much as they had during the chunk.

| Two streams beside a prompt | Before | Now |
|---|---|---|
| Longest pause, prompt of 4,000 tokens | 1.10 s | 0.13 s |
| Longest pause, 16,000 tokens | 1.09 s | 0.16 s |
| Both streams together during the 16,000 tokens | 62 tok/s | 69 tok/s |
| First token of the 16,000 tokens | 6.6 s | 6.2 s |

The two columns were measured on different days, the second with 700 more expert slots, which is a part of the last two rows'
gain. When only a part of these steps' time counted, the prompt took 7.7 s.

**The same output as alone.** In a shared step, decoded tokens went through the prefill kernels, which round
differently, and 6 of 10 simultaneous requests of 60 to 100 tokens gave another answer than one by one, also at
temperature 0. Now they always take the decode kernels, and all 10 give the same answers as one by one. Two cases still
round differently:

- Next to a request with more than 2,051 tokens of context, all tokens of a decode step take the kernel that reads
  [selected keys only](#5-attention-and-long-contexts).
- A prompt with at most 16 tokens left to compute takes the decode kernels, but not if it shares its step with another
  prompt.

`--decode-prefill-tokens` still limits how much prefill a step may contain while others decode.

### Clients that go away

Code: `Reader` and `_while_connected` in `server/http.py`.

When a client closes its connection, because of a timeout or because the user stops the answer, its request ends within
a step. This used to be so only for streams. Other requests ran to their end, which without `max_tokens` can be the rest
of the context. A client that closes only its sending side counts as gone too.

### Long prompts next to other requests

A prompt of several steps used to take the whole token budget of each step until it was done, and requests that
came later waited for it: 9 minutes in the worst case with a 480K prompt. Admitting them alone would not have
helped, as a step with a chunk of 4,096 of its tokens takes about 5 s and gives every other request one token. Now
(`_schedule` in `engine/engine.py`):

- **Time is shared.** After a step with a chunk of a long prompt, steps without one follow for as long as it took, if
  there is anything else to compute (`--long-prompt-share`, default 0.5). Alone, a long prompt runs as before.
- **Several long prompts take turns**: the oldest one, and the one with the least left to compute.
- **Requests start only if the running prompts keep the KV blocks they will need**, and never displace an older
  request. A long prompt that finds no slot or blocks because of younger requests is let in before more of those.

Requests that arrive during a long prompt, streamed (150 tokens each):

| | Before | Now |
|---|---|---|
| One short request during a 97K prompt: first token | 45 s | 1.7 s |
| - its last token | 47.5 s | 5.4 s |
| Six short requests 4 minutes into a 480K prompt: last token | 311 s | 4.6 s |
| 23K prompt 5 minutes into a 480K prompt: first token | not measured (over 4 minutes) | 37 s |
| The 97K prompt itself, with 7 short requests (before: 1) | 55 s | 56 s |
| The 480K prompt itself, with the requests above and 3 more | 548 s (12 short requests) | 573 s |

The cost: a request that decodes for a long time takes half of the time from a long prompt, which can then take up to
twice as long.

### Prefix caching

KV blocks can be shared between requests, but a DeltaNet layer's state summarizes the whole prefix and
cannot be cut into blocks. A cache entry is therefore a set of shared KV blocks **plus** a snapshot of
all recurrent states at that position, kept in pinned host memory (33 MB). The prefill step writes the snapshot in the
middle of its chunk, so no extra step is needed. Each request leaves one at the last whole block of its prompt, which
the next turn of the conversation reuses.

#### Answers

Code: `_copy_states` and `_keep_answer` in `engine/engine.py`. Off with `--no-answer-cache`.

The next turn also repeats the answer, which prefill used to compute again. Now the state that decoding left at the
answer's last whole block becomes an entry as well.

- Whenever a request's output passes the end of a block, its state is copied to a free state slot (0.1 ms). When the
  answer is done, the last copy goes to the cache (2.6 ms). A verify step may pass the end with later drafts, then the
  accepted tokens up to there are [replayed](#memory-that-is-only-sometimes-used) into the copy.
- Together that costs 0.2% of the decode speed. With 8 requests that all verify drafts no slot is free, and their
  answers are computed again as before.
- The entry is of use only if the client sends the answer back as it was, and it splits into the same tokens. One of
  four answers with 1,200 tokens did not (a Korean one).

| First token of the next turn | Without | With |
|---|---|---|
| After 300 tokens | 140 ms | 59 ms |
| After 1,200 tokens | 290 ms | 86 ms |

**The next answer can differ from one without the entry**, also at temperature 0. The kept state has the same bits as
decoding without drafts, but prefill computes the same tokens with other kernels and int8 activations, and rounding
flips some expert choices. That is not worse, only different: over the last tokens of 5 answers the KL divergence between
the two is 0.17, and the other ways to compute the same text (prefill in one or two chunks, with int8 or bf16
activations, all of it by decoding) differ from each other by 0.07 to 0.27.

#### Which entry goes

Code: `evict_one`, `_likely` and `learn` in `engine/prefix_cache.py`.

There are 16 snapshots (`--prefix-cache-slots`). When all are taken, the entry with the least worth goes: the tokens to
compute again without it, counted from the next shorter entry of the same text, times how likely it is to be used.

| Entry | Likely |
|---|---|
| Last one of a conversation, end of a system prompt, where the prompts of two requests part | 1 |
| Last one inside a long prompt, for another question about the document | 0.5 |
| End of a prompt, next to the end of its answer | 0.05 |
| One that another request has gone on from | 0.02 |

- **Age counts too.** The worth is counted from a clock that rises to the worth of each likely entry that goes. So the
  entry of a long document outlives many short questions, but not for ever.
- **Clients that change the answer**, for example by leaving out the thoughts, start their next turn from the end of the
  prompt. The cache notices this and keeps those entries instead.

| Prompt tokens to compute, mean (simulated) | 8 snapshots, 512 blocks, rule before | Now |
|---|---|---|
| 16 chats in turns, 240 new tokens each time | 833 | 129 |
| 12 chats of 9,000 tokens in turns | 9,512 | 307 |
| 2 agents, tool results of 200 to 2,500 tokens | 4,476 | 1,369 |
| 9 documents of 9,000 tokens asked about in turns | 9,047 | 386 |
| 10 chats and 5 documents of 5,000 to 20,000 tokens, some more often than others | 4,385 | 875 |

With more conversations in turn than snapshots each one computes its whole prompt again (18 chats: 833).

### Shared system prompts

That entry often ends inside the user's message, so another conversation with the same system prompt
could not use it. Prefill now also stops at the first user turn and takes a snapshot there, covering the
system prompt and tools.

- System prompts under 256 tokens (`MIN_SHARED_TOKENS`) are skipped.
- Requests that arrive while another one is computing the same system prompt wait for its entry (`_pending`).
  Unrelated requests are not held back.
- Every use marks the entry as recent, so a long conversation does not evict it.

| Time to first token, 190-300 token questions | Without | First request | Later requests |
|---|---|---|---|
| 2,000-token system prompt | 1.45-1.49 s | 1.91 s | 0.47 s |
| 6,000-token system prompt | 3.6-4.1 s | 3.77 s | 0.43 s |
| 2,000 tokens, last of 8 simultaneous requests | 9.0 s | - | 2.65 s |

The first request pays for one more prefill step. Requests that hit the entry of a prompt or a system prompt produced
the same greedy tokens as cold ones ([not so](#answers) with an answer's). Compared with the feature switched off, greedy
output can differ, because chunk boundaries round the DeltaNet state (5 of 9 prompts did).

### Long documents

Code: `_snap_points` in `engine/engine.py`, `parting` in `engine/prefix_cache.py`.

Another question about the same document is a new conversation. The entries at the end of the first one's prompt and
answer are of no use to it, as they go on beyond the document. So there are two more kinds:

- **Every 4,032 tokens of a prompt** (63 blocks). A step ends at each snapshot, and next to requests that decode it has a
  few tokens less than 4,096. Snapshots every 4,096 tokens would need one more step of a few tokens each.
- **Where two prompts part.** The second question computes the rest of the document from the last of those snapshots on,
  and leaves one at the end of what it has in common with the first. From the third question on, only the question is
  left to compute. Where this entry lies depends on the questions before, so an answer [can differ](#answers) from one
  without it, as with the entries of answers. `--no-answer-cache` leaves out both.

Requests that arrive while the same document is computed wait for its entries, as with system prompts. So the prompt of
an API call with `n` > 1 is computed once.

| Time to first token | Before | Now |
|---|---|---|
| Documents of 9,000 to 20,000 tokens, first question | 4.09 s | 3.9 s |
| - second question | 4.11 s | 0.87 s |
| - third question | 4.09 s | 0.32 s |
| Three documents of 9,000 tokens in turns, later questions | 2.71 s | 0.41 s |
| Four requests at once with the same prompt of 800 tokens, the last one | 0.82 s | 0.60 s |

### KV in host memory

Code: `HostBlocks` and `free_blocks` in `engine/prefix_cache.py`, `_move_idle_blocks` and `_preempt` in
`engine/engine.py`.

When the KV blocks ran out, the least recently used entry was lost, and a preempted request computed its prompt and output
again. Now their KV goes to pinned host memory, bit for bit, and comes back when a request starts from the entry
(18,000 tokens: 0.5 GB, 45 ms).

- **Up to 4 GB** (`--prefix-cache-ram`), 153,000 tokens. The memory is taken in pieces of 256 MB when it is needed, and
  only as long as 3 GB stay available to other programs.
- **Before the blocks run out**: KV that only the cache holds takes slots from the [expert cache](#2-expert-cache). With more than
  512 such blocks on the GPU, the least recently used ones go, at most 32 per step (4 ms).
- **Each block once.** Copies are found by the tokens up to their end, so entries that begin with the same text share
  them, and the next turn of a chat copies only what is new.

| Two chats of 18,000 tokens in turns, 300 new tokens each time | Before | With the snapshots above | And with more blocks and host memory |
|---|---|---|---|
| First token of the later turns | 5.13 s | 2.02 s | 0.36 s |

## 8. Sampling

Code: `kernels/sampling.py`.

- **Two stages.** Blocks over (row, vocabulary chunk) reduce each row to statistics and its top 32
  candidates per chunk; one block per row then picks the token among them. It falls back to the full row
  only if the candidates may not contain every token to keep. The sampled tokens are the same as with
  one block per row.
- **No sort**: the top-k / top-p threshold is found by bisection, and the Gumbel-max trick draws the
  token with a single argmax.

With the 248K vocabulary and top-k 20, one row went from 1.73 to 0.04 ms.

## 9. Images

Code: `server/images.py`, `model/vision.py`, `kernels/vision.py`, `_encode` in `engine/engine.py`.

A ViT of 27 blocks turns an image into one embedding per 32 x 32 pixels, which take the place of the token embeddings, in the
main model and in the MTP pass.

- **Weights in host memory.** The encoder's 0.89 GB would take the place of 7% of the cached experts all the time. They cross
  PCIe block by block for each image instead, which takes 65 ms in all. Each block is copied on a second stream while the one
  before it is computed: 1024 x 1024 took 275 ms, then 214.
- **Patches and position embeddings on the GPU.** It gets the pixels as bytes. Numpy took 34 ms for 1024 x 1024 and 144 ms for
  2048 x 2048, now it is 151 ms and 1.19 s for the whole encoder.
  The result is the same to the last bit. With fused multiply-adds in the interpolation it was off by 1e-8, and 6 of 60
  answers about plain shapes became vague or wrong, where all 60 had been right.
- **Several images together.** The images that a step needs go through the blocks together, as many as have the tokens of the largest
  one, so the weights cross PCIe once: 8 of 256 x 256 took 568 ms, now 73; 4 of 512 x 512 took 286 ms, now 113. From
  1024 x 1024 on the computation is what takes the time (3 images: 454 ms, now 446).
- **Kept for the next turn.** Each turn of a chat sends all of its images again. The server knows the last ones (16,384 tokens, 64 MB
  of RAM at most) by the hash of the data: it does not decode them again, nor encode them where the prefix cache ends inside an
  image, as it often does in short prompts. The same question again about 1024 x 1024: 226 ms, now 51; about a JPEG of 12
  megapixels: 177 ms, now 35.
- **In the workspace of prefill.** The largest image needs 0.41 GB, less than a chunk of 4,096 tokens, so no expert slots are
  lost for it.
- **Just before the step that needs it**, and not at all if the prefix cache has the image: its key contains the image's
  hash. The next question about a picture takes 0.03 s to the first token.
- **Others go on.** Requests that decode have their steps [between the encoder's blocks](#decode-steps-during-a-prefill-step).
  Beside an image of 2048 x 2048 the longest pause of a stream is 0.14 s, and was 1.29 s when the blocks were queued without
  waiting for each.

| Image | Tokens | Encoder |
|---|---|---|
| 512 x 512 | 256 | 0.07 s |
| 1024 x 1024 | 1,024 | 0.15 s |
| 1440 x 1440 | 2,025 | 0.40 s |
| 2048 x 2048 | 4,096 | 1.2 s |

All patches attend to all others, so the time grows faster than the image. That is why the default limit (`--max-image-tokens`)
is 4,096 tokens and not the model's 16,384. Decoding a JPEG of 12 megapixels and scaling it down takes the server another 0.2 s, on
a thread of its own.

Against transformers in f32 the embeddings have a median cosine of 0.9999 or more (`tests/test_qwen4_vision.py`). Sizes are chosen
as in transformers' `smart_resize`. The scaling itself is Pillow's bicubic filter.

**Not possible:** URLs, as a client could make the server read from its own network; and `<|image_pad|>` in the text of a message,
which the tokenizer would turn into the token that stands for an image.

## Settings and trade-offs

The defaults favor quality and one to a few requests.

| Setting | Use it when | Cost |
|---|---|---|
| `SERVE_QWEN4_DENSE_INT4=gdn,attn,shared,head` | throughput with many requests matters most | quality, see below |
| `--decode-prefill-tokens 1024` | new requests should wait less for a prompt's step while others decode | slower prefill for those prompts |
| `--long-prompt-share 0.8` | long prompts matter more than the requests next to them (0.2: the other way round) | those get a fifth of the time while a long prompt is computed |
| `--max-num-batched-tokens 2048` | new requests should always wait less for a prompt's step | slower prefill of long prompts |
| `--max-model-len 131072` | prompts of up to 128K tokens | 35 s to the first token at 126K tokens; about 120 fewer expert slots, and those that a long prompt's KV takes |
| `--kv-offload --max-model-len 524288` | prompts of up to 512K tokens | 7.4 GB more RAM (25 GB in all), 4.3 minutes to the first token at 510K tokens; [see above](#contexts-beyond-the-gpu) |
| `--max-num-seqs 4` | few simultaneous requests: 160 more expert slots | requests beyond 4 wait |
| `--gpu-memory-utilization 0.5` | other programs need GPU memory: the server uses at most this share of it | the same output, [slower](#less-gpu-memory): 1 request 77 instead of 135 tok/s |
| `--prefix-cache-slots 32` | more than 16 conversations, documents or system prompts in turn | 33 MB of RAM each |
| `--prefix-cache-ram 8` | long ones among them: their KV [waits in RAM](#kv-in-host-memory) (0: none, and it is computed again) | RAM, as it is needed |
| `--no-vision` | there are never images | they are refused; 0.9 GB less RAM |
| `--max-image-tokens 1024` | images should take less time and context | details smaller than about 1 megapixel shows are lost |
| `--no-answer-cache` | the same conversation has to give the same answer at temperature 0, whether it is cached or not | slower [first token](#answers) of the next turn |
| `--draft dflash2` | one request at a time, most of all math | needs [another model](#a-draft-model-dflash2) (0.79 GB); slower for some texts |
| `--draft-head model` | the output is mostly in a script the draft head lacks | slower for the others |
| `--output-vocab all` | the output may be in [other languages](#output-vocabulary) than Korean and English | 237 MB more for the LM head; Chinese may slip into Korean answers |
| `--kv-cache-dtype fp8` | the KV cache is full most of the time | quality [close to bf16](#contexts-beyond-the-gpu) in English, Korean and code; unused KV memory does not [hold experts](#kv-memory-as-expert-cache) |
| `--kv-cache-dtype nvfp4` | as fp8, or `--kv-offload` with little RAM | [slightly worse in Korean](#kv-cache-in-4-bits), slower prefill of long prompts |

`--weight-dtype w8a8` is the default. `int8` keeps [bf16 activations](#int8-activations) in prefill.

### Dense weights in int4

Quality against bf16 dense weights (int4 experts throughout), over 4,096 positions of English, math,
Korean and code text:

| int4 groups | KL divergence | Same top token | Loss (NLL) |
|---|---|---|---|
| none (default) | 0.023 | 94.7% | 1.411 |
| `head` | 0.045 | 90.4% | 1.417 |
| `gdn,attn,shared,head` | 0.183 | 82.8% | 1.489 |
| `hc` | 1.266 | 65.4% | 2.480 |

- `gdn,attn,shared,head` raised 16-request throughput from 267 to 350 tok/s (before the admission
  filter). Perplexity is about 8% worse than with int8. GSM8K (128 questions) and ARC-Challenge (400)
  showed no drop, but samples this small cannot rule out one of a few points.
- **Never include `hc`** (the hyper-connections): perplexity nearly triples.

## Tried and dropped

| Idea | Result |
|---|---|
| LFU or frequency-aware replacement instead of LRU | nearly the same misses in simulation on recorded routing |
| Copying prefill misses in asynchronously after the step | slower: the same experts crossed PCIe again |
| Fusing the hyper-connection act, up GEMM and mix into one kernel | the kernel got faster, the whole step 0.3 ms slower; without the act it pays off ([above](#hyper-connection-kernels)) |
| Broadcasting the token row in the expert GEMM instead of gathering rows | 1.8 -> 2.1 ms (reading the [rows of all tokens](#grouping-by-expert) needs neither) |
| Reading decode n-gram rows on background threads | decode about 5% slower, probably from competing for the GIL |
| [Copies](#prompt-lookup) after matches of 3 or 4 tokens instead of 8 | code up to 4% faster, JSON 6 to 11% slower: after `"city":` a match says little about the next value. No gain either if three MTP drafts have to agree with them |
| Other tiles or occupancy for the dense GEMMs, gate and up in blocks of their own, prefetching in the gate kernel | no gain |
| Expert GEMMs that convert two weights per operation, or have one loop for hits and misses | no gain; the path for misses costs nothing (34.2 and 34.3 us) |
| Short prompts as decode steps of 16 tokens, which need no copies | 64 tokens: 86 -> 146 ms |
| Accepting drafts by the ratio of probabilities (speculative sampling) instead of comparing them with the sampled token | 0.656 instead of 0.642 accepted at temperature 1, 0.729 and 0.728 at 0.6; drafts drawn with the model's own noise: 0.657 and 0.659 |
| The draft head in int4 | 126.7 -> 127.2 tok/s, at temperature 1 128.6 -> 128.4 |
| Smaller prefill chunks, reading the n-gram rows with io_uring | no gain |
| MTP passes as CUDA graphs | same bits, but only 0.17 ms (0.9%) per step: launching from Python (1.1 ms per step) mostly overlaps the GPU's work |
| Launching decode kernels with programmatic dependent launch | 7% slower for all kernels (117 -> 108 tok/s), 1% slower for only the small ones |
| Fusing the routing's top-k with the slot plan, and the DeltaNet convolution with its state update | 0.1% and 0% |
| Copying a decode step's misses a layer ahead | the next router, applied to this layer's MoE input, names 44% of the misses in its first 8 guesses and 68% in 16, for 21 and 71 copies per step; with the state after this layer it is 72% in 8, but then only the attention's time is left for the copy |
| Dense weights in 6 bits | about 300 more expert slots (estimated), but KL 0.020 (English), 0.027 (code) and 0.064 (Korean) against int8, where rounding alone gives 0.010, 0.011 and 0.028; the same top token in 89% of the Korean positions |
| One key selection for all MTP passes of a step | saves at most 0.1 ms of an 18.6 ms step at 32K tokens, and this checkpoint's configuration does not ask for it |
| Sharing the draft head's rows with the full LM head (138 MB) | with `--output-vocab all`: choosing whole tiles of tokens covers 80% instead of 97% of Korean output, and reordering was estimated at under 1%. The reduced head [does it](#output-vocabulary) |
| Public [fine-tuned versions](#fine-tuned-draft-models) of the DFlash2 draft model | 126 to 128 tok/s, against 132 and 138 with the original |
| An int4 copy of the whole LM head for drafts | the memory is worth more as expert cache with several requests; about even with one |

## Where time goes now

Candidates for further work, from profiles taken along the way:

- **One request**: almost all of a step is GPU time. Fewer bytes per token (lower-bit dense weights) or
better drafts would help most. The dense weights do not go below int8 without a loss of quality
  ([6 bits](#tried-and-dropped), [int4](#dense-weights-in-int4)).
- **Many requests**: expert misses over PCIe. More cache slots help directly: 5% more gave 8 requests
  10%.
- **PCIe itself**: the GPU can do 5.0 x8, but this board's slot is 4.0. On a board with 5.0 every miss would cost half.
- **Prefill**: the GEMMs take about half of a chunk's GPU time, attention and key selection a tenth at 28K tokens of
  context and a sixth at 118K. Short prompts still wait mostly for PCIe: fewer or smaller misses are what would help
  them. N-gram rows that are not in the page cache yet cost more: 2,048 tokens take 0.80 instead of 0.46 s.
