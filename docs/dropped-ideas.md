# Ideas that were dropped

What did not make the server faster, so that nobody tries it again without a new reason. Most were built and measured; those marked
"synthetic" or "simulated" were only estimated that way ([what that means](measuring.md#words)). Ideas that are still open are in
[todo.md](todo.md).

## Expert cache and weights

| Idea | Result |
|---|---|
| LFU or frequency-aware replacement instead of LRU | nearly the same misses in simulation on recorded routing |
| Copying prefill misses in asynchronously after the step | slower: the same experts crossed PCIe again |
| Copying a decode step's misses a layer ahead | the next router, applied to this layer's MoE input, names 44% of the misses in its first 8 guesses and 68% in 16, for 21 and 71 copies per step; with the state after this layer it is 72% in 8, but then only the attention's time is left for the copy |
| Dense weights in 6 bits | about 300 more expert slots (estimated), but KL 0.020 (English), 0.027 (code) and 0.064 (Korean) against int8, where rounding alone gives 0.010, 0.011 and 0.028; the same top token in 89% of the Korean positions |
| The experts of a layer next to each other in the GPU cache | no change (synthetic) |

## Decode kernels

| Idea | Result |
|---|---|
| Fusing the hyper-connection act, up GEMM and mix into one kernel | the kernel got faster, the whole step 0.3 ms slower; without the act it pays off ([details](decode.md#hyper-connection-kernels)) |
| Broadcasting the token row in the expert GEMM instead of gathering rows | 1.8 -> 2.1 ms (reading the [rows of all tokens](memory.md#grouping-by-expert) needs neither) |
| Other tiles or occupancy for the dense GEMMs, gate and up in blocks of their own, prefetching in the gate kernel | no gain |
| Expert GEMMs that convert two weights per operation, or have one loop for hits and misses | no gain; the path for misses costs nothing (34.2 and 34.3 us) |
| Launching decode kernels with programmatic dependent launch | 7% slower for all kernels (117 -> 108 tok/s), 1% slower for only the small ones |
| Fusing the routing's top-k with the slot plan, and the DeltaNet convolution with its state update | 0.1% and 0% |
| Independent kernels as parallel branches of the CUDA graph | the two projections of an attention layer: 59.5 -> 57.2 us, less than 1% of a step (synthetic) |
| Fusing more decode kernels | a launch inside a graph costs 0.57 us, so all 802 of a one-token step are about 4% of it (synthetic) |
| The shared expert's columns in twice as many blocks | gate/up 9% slower with 8 experts, 5% faster with 22 (synthetic) |

## Drafts

| Idea | Result |
|---|---|
| [Copies](speculative-decoding.md#prompt-lookup) after matches of 3 or 4 tokens instead of 8 | code up to 4% faster, JSON 6 to 11% slower: after `"city":` a match says little about the next value. No gain either if three MTP drafts have to agree with them |
| Accepting drafts by the ratio of probabilities (speculative sampling) instead of comparing them with the sampled token | 0.656 instead of 0.642 accepted at temperature 1, 0.729 and 0.728 at 0.6; drafts drawn with the model's own noise: 0.657 and 0.659 |
| The draft head in int4 | 126.7 -> 127.2 tok/s, at temperature 1 128.6 -> 128.4 |
| MTP passes as CUDA graphs | same bits, but only 0.17 ms (0.9%) per step: launching from Python (1.1 ms per step) mostly overlaps the GPU's work |
| One key selection for all MTP passes of a step | saves at most 0.1 ms of an 18.6 ms step at 32K tokens, and this checkpoint's configuration does not ask for it |
| Sharing the draft head's rows with the full LM head (138 MB) | with `--output-vocab all`: choosing whole tiles of tokens covers 80% instead of 97% of Korean output, and reordering was estimated at under 1%. The reduced head [does it](decode.md#output-vocabulary) |
| Public [fine-tuned versions](speculative-decoding.md#fine-tuned-draft-models) of the DFlash2 draft model | 126 to 128 tok/s, against 132 and 138 with the original |
| An int4 copy of the whole LM head for drafts | the memory is worth more as expert cache with several requests; about even with one |

## Prefill

| Idea | Result |
|---|---|
| Short prompts as decode steps of 16 tokens, which need no copies | 64 tokens: 86 -> 146 ms |
| Smaller prefill chunks, reading the n-gram rows with io_uring | no gain |
| Long prompts layer by layer instead of chunk by chunk, so that experts cross PCIe less often | a chunk waits for PCIe for 80 of its 828 ms, so 10% at most. More only with a small expert cache: 384 of 1,130 ms with 48% of the experts missing (synthetic) |

## N-gram rows and the server

| Idea | Result |
|---|---|
| Reading decode n-gram rows on background threads | decode about 5% slower, probably from competing for the GIL |
| Reading n-gram rows faster from the disk | the disk gives 72,000 rows per second, also to 512 threads with O_DIRECT, and `RowReader` gets 68,000 (measured) |
| Keeping the n-gram rows of earlier texts in memory | of a new text's rows, 32% occurred in the 100,000 to 250,000 tokens before it. 0.4 GB of RAM would save 0.1 of the 0.8 s to the first token after 2,048 tokens, and only if the page cache does not have them (measured on documentation and Python code) |
| Streaming one event per step instead of one per token | an event takes the event loop 81 us: 2.4% of a core at 300 tok/s (measured, with a fake engine) |
