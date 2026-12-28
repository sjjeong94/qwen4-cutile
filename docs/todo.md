# To do

What could still make the server faster. What is done, and what was tried and dropped, is in
[optimizations.md](optimizations.md) and not repeated here.

First of all: [measure again](#measure-again) what the last changes do. Otherwise only ideas of a few percent each are
left.

| Item | Effect | Evidence | Change |
|---|---|---|---|
| [LM head in two planes of 4 bits](#lm-head-in-two-planes) | 0.5 ms per step: 3% with one request, 1% with 8 | measured in part | medium |
| [Idle DeltaNet state slots as expert slots](#idle-state-slots-as-expert-slots) | 2% with one request, nothing with 8 that verify drafts | simulated | medium |
| Take the desktop off this GPU | 300 MiB: 2.5% more expert slots | estimated | none in the code |
| int8 activations in decode | about 5% | measured | changes the output |

Also: [checked, and not worth doing](#checked-and-not-worth-doing).

**About the numbers.** They are from December 28, 2026, on the machine described in [optimizations.md](optimizations.md).
"Simulated" is the real scheduler or expert cache with a fake model, or recorded routing: it counts tokens and misses,
not time. Measure before and after each change: `bench/run.py` for the engine, `bench/serving.py` for documents, chats
and streams.

## Measure again

When the last changes were made, the PCIe link of this machine had got stuck at 2.5 instead of 16 GT/s, with 1 instead of
12 GB/s. Their output was tested, but no time measured since then says anything. To see the link's speed while the
server computes an answer (4 is right, 1 is too slow; idle it is always 1):

    nvidia-smi --query-gpu=pcie.link.gen.current --format=csv

- [ ] `bench/run.py --check`. The speed of all steps, expected as before.
- [ ] `bench/serving.py --save-baseline`. There is no `bench/baseline_serving.json` yet. The numbers in
  [optimizations.md](optimizations.md) are from before the time of
  [decode steps during a prefill step](optimizations.md#decode-steps-during-a-prefill-step) counted in full: a long prompt
  beside two streams should now take about 6.9 instead of 7.7 s, and the streams get less.
- [ ] [Popular experts while nothing runs](optimizations.md#popular-experts-while-nothing-runs): the first token of short
  prompts that come after a pause, about 13 ms sooner by the simulation.
- [ ] [Only almost certain drafts](optimizations.md#drafts-with-a-small-expert-cache) for several requests on a small expert
  cache: 2 and 8 requests in `bench/run.py --set gpu_memory_utilization=0.5` (60 and 54 tok/s before) and 0.75 (141 and 116).

## LM head in two planes

Code: `_logits` in `model/qwen4.py`, `kernels/gemm.py`, `kernels/sampling.py`.

Reading the int8 head takes 1.27 ms of a decode step, and a 4-bit weight of the same shape 0.68 ms (for 1 to 16 rows).
With the high and the low four bits of each weight in planes of their own, a step would read the high ones for all
tokens, and the low ones only for the candidates.

- **The candidates are a guess.** The low halves of a row together could change a logit by more than the spread of all
  logits. They do not in practice, but no bound proves it. Where too few candidates are left, the whole head has to be
  read after all.
- **More than the largest logits is needed** for log probabilities, penalties, and top-p, which counts the probability
  of all tokens.

## Idle state slots as expert slots

Code: `Qwen4Cache`, `ExpertStore.lend` and `reclaim`, `Engine._extra_slots`.

There are 16 state slots of 33 MB. One request uses 3 of them at most: its own, one for the state before its drafts, and
one for the copy that [the next turn](optimizations.md#answers) starts from. The other 13 could hold experts, as
[unused KV blocks](optimizations.md#kv-memory-as-expert-cache) do.

- **Layout.** The recurrent matrix of a layer (1 MB) is as large as the gate/up part of an expert slot, and as the down
  parts of two slots next to each other. So the 30 matrices of a state slot fit exactly into 20 expert slots. The
  convolution states (1.6 MB) need memory of their own.
- **Effect.** With 285 more slots a decode step of one request misses 9.4 instead of 11.1 experts, and 14.3 instead of
  17.1 in the first ten steps of an answer (0.135 ms each).

## Checked, and not worth doing

| Idea | Result |
|---|---|
| Independent kernels as parallel branches of the CUDA graph | the two projections of an attention layer: 59.5 -> 57.2 us, less than 1% of a step (synthetic) |
| Fusing more decode kernels | a launch inside a graph costs 0.57 us, so all 802 of a one-token step are about 4% of it (synthetic) |
| Long prompts layer by layer instead of chunk by chunk, so that experts cross PCIe less often | a chunk waits for PCIe for 80 of its 828 ms, so 10% at most. More only with a small expert cache: 384 of 1,130 ms with 48% of the experts missing (synthetic) |
| The experts of a layer next to each other in the GPU cache | no change (synthetic) |
| The shared expert's columns in twice as many blocks | gate/up 9% slower with 8 experts, 5% faster with 22 (synthetic) |
| Streaming one event per step instead of one per token | an event takes the event loop 81 us: 2.4% of a core at 300 tok/s (measured, with a fake engine) |
| Reading n-gram rows faster from the disk | the disk gives 72,000 rows per second, also to 512 threads with O_DIRECT, and `RowReader` gets 68,000 (measured) |
| Keeping the n-gram rows of earlier texts in memory | of a new text's rows, 32% occurred in the 100,000 to 250,000 tokens before it. 0.4 GB of RAM would save 0.1 of the 0.8 s to the first token after 2,048 tokens, and only if the page cache does not have them (measured on documentation and Python code) |

"Synthetic" is GPU time with the real int4 experts but random dense weights.
