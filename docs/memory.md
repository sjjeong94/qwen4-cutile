# Weights and the expert cache

Where the model's 113.6 GB are, and how as many experts as possible get onto a GPU of 16 GB. Part of the
[optimizations](optimizations.md). How to read the numbers: [measuring.md](measuring.md).

- [Weight placement and quantization](#weight-placement-and-quantization): int8, int4, and what lower precision costs
- [Expert cache](#expert-cache): reading misses, which experts are in it, and bookkeeping
- [Memory for more experts](#memory-for-more-experts): what gives way to experts while it is not needed
- [N-gram rows](#n-gram-rows): reading the 41 GB table from the disk, and its 4-bit copy

## Weight placement and quantization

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
  decode step takes 21 instead of 27 us, and none of the tile sizes got slower ([2](decode.md#blocks-per-sm) since it computes
  the shared expert as well). The down GEMM keeps 4: with 3 or 2 its
  variant that also stores misses **hangs the GPU** (cuda-tile 1.8.1, with f32 scales too).

| | `main` before | bf16 pairs |
|---|---|---|
| Expert slots | 6,437, 6,449 | 6,632, 6,644 |
| 1 request, greedy | 103.5, 103.4 tok/s | 107.9, 110.2 tok/s |
| 8 requests | 179.8, 180.1 tok/s | 200.2, 200.8 tok/s |

At a fixed 6,336 slots, 8 requests went from 173 to 182 tok/s, so about half of the gain is the kernels'.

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

## Expert cache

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

## Memory for more experts

GPU memory that nothing else needs holds experts. What needs it only sometimes lends it to them.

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
[prefix cache](scheduling.md#prefix-caching) count as used blocks. fp8 and NVFP4 KV would fill only part of a slot and keep their own memory.

**More blocks** (`MORE_KV_BLOCKS`, `ExpertStore.share`). The table is from 512 blocks, one request of 32K tokens. An
unused block costs only its 45 KB, so by default there are now 2,048 (131,072 tokens), for conversations and documents
[in the prefix cache](scheduling.md#kv-in-host-memory). The additional ones take the place of 42 experts.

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
drafts, and one for the copy that [the next turn](scheduling.md#answers) starts from. The others hold experts.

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
  [almost certain ones](speculative-decoding.md#drafts-with-a-small-expert-cache). Letting requests wait helps too, but then the last ones wait
  long for their first token: with `--max-num-seqs 2 --spec-max-batch 1` 8 requests had 66 instead of 54 tok/s.
- **What counts** is what `nvidia-smi` shows for the process: the memory pool, and up to 206 MiB outside of it (the CUDA
  context, the kernels' code, graphs), for which 256 MiB are set aside.
- **The least** is what any step may need at once: 512 slots that the KV cache may take back, 430 for the temporaries of
  a prefill step, and 576 for decode steps and copies under way. That is 0.37 of this GPU. With less the server does not
  start, and says how much is missing. At 0.371 the heaviest mixes (16 requests at once with prompts of 1 to 4,097 tokens,
  4 with 5,000, one with 32,000) ran within the limit.
- **Longer contexts** need more memory for keys and values. `--max-model-len 131072` works from 0.54 on, and with
  `--kv-offload` also at 0.5: a prompt of 56,000 tokens takes 29 s to the first token there, then 55 tok/s.

## N-gram rows

Code: `RowReader`, `read_ahead`, `_ngram_lookup` in `model/qwen4.py`.

Every token needs 16 rows of the n-gram table, at effectively random positions: 256 bytes each of 41 GB in bf16, 72 of 11.5 GB in the
[int4 copy](#n-gram-table-in-int4). The times up to there are with bf16.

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

### N-gram table in int4

Code: `model/ngram_table.py`. On by default; `--ngram-dtype bf16` reads the checkpoint's table.

The first start makes a 4-bit copy of the table in `~/.cache/serve/<model>-ngram-int4` (or `SERVE_QWEN4_NGRAM_CACHE`), in about 3
minutes: 11.5 GB, next to the checkpoint's 41. A row is 72 bytes instead of 256: 128 codes and a bf16 scale for each 32 of them, chosen
like the experts' scales. The relative error is 9.2%. The host turns the rows back into bf16.

| Rows of | bf16: disk / page cache | int4: disk / page cache |
|---|---|---|
| 1 token | 0.47 / 0.05 ms | 0.28 / 0.07 ms |
| 2,048 tokens | 554 / 42 ms | 316 / 47 ms |

(Random rows, nothing of either file in the page cache before.) So the rows of a new 2,048-token prompt come 0.24 s sooner; the time to the
first token was not measured with cold rows. With the rows in the page cache the speed is the same.

It may cost some quality: KMMLU 71.3 instead of 72.8% right ([evaluation.md](evaluation.md#n-gram-table-in-int4)), which
may be chance.
