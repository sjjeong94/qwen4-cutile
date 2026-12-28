# To do

What could still make the server faster, the most useful first. What is done, and what was tried and dropped, is in
[optimizations.md](optimizations.md) and not repeated here.

The largest gains left are in serving: the prefix cache and the KV pool. For the decode kernels only ideas of a few
percent each are left.

- [ ] [Benchmarks for serving](#benchmarks-for-serving): today's do not show items 1 to 4
- [ ] [1. Prefix snapshots inside long prompts](#1-prefix-snapshots-inside-long-prompts) (small change)
- [ ] [2. A larger KV pool, then RAM behind it](#2-a-larger-kv-pool-then-ram-behind-it) (a flag, then a medium change)
- [ ] [3. Closed connections without streaming](#3-closed-connections-without-streaming) (small change)
- [ ] [4. Decode steps during a prefill chunk](#4-decode-steps-during-a-prefill-chunk) (large change)
- [ ] [5. Smaller items](#5-smaller-items)

Also: [checked, and not worth doing](#checked-and-not-worth-doing).

**About the numbers.** They are from December 28, 2026 (commit 40be268), on the machine described in
[optimizations.md](optimizations.md). The checkpoint was not on it, so **nothing here was timed with the real model**:
measure before and after each change. Each number is one of these:

| Label | Meaning |
|---|---|
| simulated | the real scheduler, prefix cache and HTTP server with a fake model: counts tokens and steps, not time |
| synthetic | GPU time with the real int4 experts but random dense weights. A prefill chunk of 4,096 tokens took 828 ms; with the real model it is 855 ms (8,188 tokens in 1.71 s) |
| documented | from [optimizations.md](optimizations.md) or `bench/baseline.json` |
| estimated | calculated from the others |

## Benchmarks for serving

`bench/run.py` drives the engine without the HTTP server and with the prefix cache off. To add:

- another question about the same long document: time to its first token (item 1)
- long chats in turns: time to the first token of each turn (item 2)
- streams that run while a long prompt arrives: the longest pause between two tokens (item 4)

For item 3 a test next to those in `tests/test_http.py` will do.

## 1. Prefix snapshots inside long prompts

Code: `_admit` (`snap_points`) and `_chunk` in `engine/engine.py`, `engine/prefix_cache.py`.

The DeltaNet state is kept only at the end of the system prompt, of the prompt and of the answer. The next turn of a
conversation finds it there. A new conversation with another question about the same document does not, and computes the
whole document again.

**Change:** a snapshot every 4,032 tokens as well (63 blocks), counted from the start of the prompt.

| 146 documents of 6,000 to 26,000 tokens (simulated) | Now | With the snapshots |
|---|---|---|
| Prompt tokens computed for the second question, mean | 12,200 | 1,560 |
| - at most | 25,800 | 4,070 |
| Prefill steps for the first question, mean | 5.4 | 5.6 |

For a document of 20,000 tokens the first token of the second answer would come after about 0.5 instead of 4.6 s
(estimated).

- **Why 4,032 and not 4,096:** a chunk has to end at each snapshot, since chunk ends round the state, and a request that
  starts from a snapshot should compute the same as one that does not. Next to requests that decode, a chunk is a few
  tokens shorter than 4,096. Snapshots every 4,096 tokens would then add steps of a few tokens: 6.5 to 7.7 steps
  instead of 5.4 next to 3 to 8 requests (simulated). With 4,032 the chunks end at the same places in all these cases.
- **Cost:** 33 MB of RAM and 2.6 ms for each snapshot (documented).
- **More rows:** the default of `--prefix-cache-slots`, 8, is too small for this. With three documents of 9,000 tokens
  asked about in turns, 8 rows gained nothing and 12 were enough (simulated). The rule for
  [which entry goes](optimizations.md#which-entry-goes) was made for chats and needs another look.

## 2. A larger KV pool, then RAM behind it

Code: `_plan_offload_model` and `_preempt` in `engine/engine.py`, `LendingPool` and `evict_one` in
`engine/prefix_cache.py`.

By default all requests and all cache entries share 512 KV blocks, which is 32,768 tokens. When they run out, the KV of
the entry that goes is lost, and so is that of a preempted request.

| Two chats of 18,000 tokens in turns, 300 new tokens each time | 512 blocks (default) | 2,048 blocks |
|---|---|---|
| Prompt tokens computed per turn (simulated) | 18,400 to 18,800 | 310 to 360 |
| Time for them (estimated) | 4.2 s | 0.2 s |

1. **Try the flag first:** `--num-kv-blocks 2048`. The expert cache
   [uses the free blocks](optimizations.md#kv-memory-as-expert-cache), so the 1,536 additional ones cost only 69 MB for
   good (45 KB each). A block in use takes one expert slot: each of the two chats takes 3.7% of the slots. This is from
   reading the code and was not tried on the server. If it holds, it could become the default. It does not fit every
   memory limit: the server would need at least 3,054 expert slots to start, and `--gpu-memory-utilization 0.5` leaves
   2,851.
2. **Then RAM:** copy the KV of evicted entries and preempted requests to pinned host memory instead of dropping it.
   18,000 tokens are 0.5 GB, about 40 ms over PCIe (estimated). The copy has to keep the bits. `HostTier` stores fp8, so
   it cannot be used as it is.

## 3. Closed connections without streaming

Code: `HTTPServer._handle` in `server/http.py`, `chat` and `completions` in `server/openai_api.py`.

While a handler runs, nothing watches the connection. If the client of a request without streaming goes away, because of
a timeout for example, the request still runs to its end. Without `max_tokens` that can be the rest of the context.

| 600 tokens requested (simulated) | Client leaves after | Request ends after |
|---|---|---|
| Streaming | 57 tokens | 60 tokens |
| Not streaming | 58 tokens | 600 tokens |

**Change:** wait for the handler and for the end of the connection at the same time, and cancel the handler if the
client goes first. `chat` and `completions` already abort their requests when they are cancelled. Bytes that a client
sends ahead for its next request must not get lost.

## 4. Decode steps during a prefill chunk

Code: `_body` and `_graph_step` in `model/qwen4.py`, `ExpertStore`.

A step is one pass over all layers. So while a chunk of 4,096 tokens is computed, all other requests wait: 0.83 s
(synthetic), and 2 s and more in long contexts (documented).

- **Change:** the host launches a prefill layer by layer anyway. A captured decode graph could run every few layers.
- **Effect:** the longest pause would be about 0.1 s (estimated). The decodes would also keep their own kernels, whose
  rounding differs from that of the [prefill kernels](optimizations.md#continuous-batching) they go through now.
- **In the way:** the expert cache does its bookkeeping between steps. `reclaim` and `workspace` assert that no prefill
  holds its ring of slots, so the KV blocks of these decode steps have to be reserved before the chunk starts.
- **Until then:** `--decode-prefill-tokens 1024` makes the pauses shorter and those prompts slower.

## 5. Smaller items

Decode has little room left. A one-token step with all of its experts on the GPU takes 10.3 ms (synthetic). Only reading
its 3.0 GB of weights at the full 448 GB/s would take 6.6 ms, and the largest GEMMs already read 370 to 410 GB/s.

| Item | Effect | Evidence | Change |
|---|---|---|---|
| Copy popular experts in while idle | first token of a short prompt 20 to 45 ms sooner (128 tokens: 180 ms) | documented | small |
| Set drafts and simultaneous requests by the size of the expert cache | at `--gpu-memory-utilization 0.5`: 2 requests 60 -> 71 tok/s, 8 requests 54 -> 66 | documented, with flags set by hand | small |
| Compute the prompt once for `n` > 1 | 800 tokens and n = 4: 3,200 -> 896 tokens computed | simulated | small: wait for the first one's entry, as `_shared_pending` does for system prompts |
| Take the desktop off this GPU | 300 MiB: 2.5% more expert slots | estimated | none in the code |
| LM head in two planes of 4 bits: every token with the high one, only candidates exactly | 0.6 ms per step, about 3% (the head takes 1.3 ms, synthetic) | estimated | medium: has to fall back to the whole head where the candidates may not be enough |
| Idle DeltaNet state slots as expert slots | about 2% with one request, nothing with 8 that verify drafts | estimated | medium. `--max-num-seqs 4` frees 160 slots today |
| Fewer n-gram rows from disk | 2,048 tokens 0.80 -> 0.46 s at best | documented | medium |
| int8 activations in decode | about 5% | documented | changes the output |

## Checked, and not worth doing

| Idea | Result |
|---|---|
| Independent kernels as parallel branches of the CUDA graph | the two projections of an attention layer: 59.5 -> 57.2 us, less than 1% of a step (synthetic) |
| Fusing more decode kernels | a launch inside a graph costs 0.57 us, so all 802 of a one-token step are about 4% of it (synthetic) |
| Long prompts layer by layer instead of chunk by chunk, so that experts cross PCIe less often | a chunk waits for PCIe for 80 of its 828 ms, so 10% at most. More only with a small expert cache: 384 of 1,130 ms with 48% of the experts missing (synthetic) |
| The experts of a layer next to each other in the GPU cache | no change (synthetic) |
| The shared expert's columns in twice as many blocks | gate/up 9% slower with 8 experts, 5% faster with 22 (synthetic) |
| Streaming one event per step instead of one per token | an event takes the event loop 81 us: 2.4% of a core at 300 tok/s (measured, with a fake engine) |
| Keeping the prefix cache's hashes with the request | a lookup over 126,000 tokens takes 0.8 ms (measured) |
