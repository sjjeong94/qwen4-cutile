# To do

What could still make the server faster. What is done, and what was tried and dropped, is in
[optimizations.md](optimizations.md) and not repeated here.

Only ideas of a few percent each are left, and one that could give more, but only in Korean and only if training works.

| Item | Effect | Evidence | Change |
|---|---|---|---|
| [LM head in two planes of 4 bits](#lm-head-in-two-planes) | 0.35 ms per step at most with the server's `--output-vocab ko-en`: 2% with one request (0.5 ms with `all`) | measured in part | medium |
| [A draft model fine-tuned on Korean](#a-draft-model-fine-tuned-on-korean) | about 12% for one request in Korean with `--draft dflash2`, if it gets 2.2 instead of 1.89 tokens per step | a guess | training code is there; to do: 1 to 2 million tokens, and the training |
| Take the desktop off this GPU | 120 to 300 MiB: up to 2.5% more expert slots, and perhaps more while it draws | estimated | none in the code |

Also: [checked, and not worth doing](#checked-and-not-worth-doing).

**About the numbers.** They are from December 28, 2026 (those of the draft model: January 1, 2027), on the machine described in [optimizations.md](optimizations.md).
"Simulated" is the real scheduler or expert cache with a fake model, or recorded routing: it counts tokens and misses,
not time. Measure before and after each change: `bench/run.py` for the engine, `bench/serving.py` for documents, chats
and streams.

**Before measuring**, look at two things that make numbers worthless without an error:

- **The PCIe link.** On December 28 it had got stuck at 2.5 instead of 16 GT/s until the next boot. While the server computes an
  answer, this has to say 4 (idle it is always 1): `nvidia-smi --query-gpu=pcie.link.gen.current --format=csv`
- **The desktop.** With 275 instead of 118 MiB of GPU memory in use before the start, one request had 124 instead of 134
  tok/s with the same code. The 100 expert slots less explain 1 of the 10; the rest is probably the desktop drawing.

## LM head in two planes

Code: `_logits` in `model/qwen4.py`, `kernels/gemm.py`, `kernels/sampling.py`.

Reading the int8 head takes 1.27 ms of a decode step, and a 4-bit weight of the same shape 0.68 ms (for 1 to 16 rows).
With the 136,064 rows of `--output-vocab ko-en` it is 0.74 and 0.39 ms.
With the high and the low four bits of each weight in planes of their own, a step would read the high ones for all
tokens, and the low ones only for the candidates.

- **The candidates are a guess.** The low halves of a row together could change a logit by more than the spread of all
  logits. They do not in practice, but no bound proves it. Where too few candidates are left, the whole head has to be
  read after all.
- **More than the largest logits is needed** for log probabilities, penalties, and top-p, which counts the probability
  of all tokens.

## A draft model fine-tuned on Korean

Fine-tuning DFlash2 in general is not worth it: three public models that did were
[not faster here](optimizations.md#fine-tuned-draft-models). None of their model cards mentions Korean, where the first draft is
right in 38% of the positions of an answer and a perfect drafter would be in 86%.

- **The gain is a guess.** 2.2 instead of 1.89 tokens per step would be about 139 instead of 124 tok/s. The MTP is no better in
  Korean (1.84 tokens per step), so it may just be hard to predict.
- **Data**: the main model's own output. `bench/results` has 11 million tokens, but they are mostly English, also the reasoning
  about Korean questions. New Korean text takes about an hour per 1 to 1.5 million tokens (8 requests at once).
- **Scale**: KyokoTanaami's model card gives 4 million tokens and 43 minutes on one H100.
- **On this machine** the main model and the training hardly fit into 16 GB together, so the hidden states have to be stored first.
  With the projection (`fc`) frozen they take 4 KB per token, 16 GB for 4 million.
- **Built**: collecting the data and the training, see [training.md](training.md). An epoch of 1 million tokens takes 20 minutes here.
- **Where it fails** (`bench/drafts.py`, all positions of 32 answers): the main model's most likely token is the first draft in 55%,
  a candidate that was not chosen in 22%, and no candidate in 23%. So the layers have to learn, not only the selector.
- **Fitting it to this engine's quantization** will probably not help by itself: in an
  [experiment with Qwen3-8B](https://docs.vllm.ai/projects/speculators/en/latest/research/hyperparameter-tuning/verifier-precisions/dflash2-qwen3-8b-quantized-verifier-distillation-shangrilar/)
  training against the quantized model made almost no difference.

Try it with 1 to 2 million tokens first, and go on only if Korean prompts it has not seen get at least 10% more tokens per step.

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
