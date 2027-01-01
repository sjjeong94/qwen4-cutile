# To do

What could still make the server faster. What is done is in [optimizations.md](optimizations.md), what was tried or checked and is not
worth doing in [dropped-ideas.md](dropped-ideas.md), and open questions about the quality of the answers in
[evaluation.md](evaluation.md#not-measured-yet). Only ideas of a few percent each are left.

| Item | Effect | Evidence | Change |
|---|---|---|---|
| [LM head in two planes of 4 bits](#lm-head-in-two-planes) | 0.35 ms per step at most with the server's `--output-vocab ko-en`: 2% with one request (0.5 ms with `all`) | measured in part | medium |
| The DFlash2 draft model [fine-tuned on Korean](training.md#results) | against the MTP: one request 3% faster in Korean, 9% in English, 20% in code; the same with 4 requests, 3% slower with 8 | measured | none for 1 or 2 requests (`--draft dflash2 --draft-model`); to do: measure follow-up turns of a chat, and perhaps more training |
| Take the desktop off this GPU | 120 to 300 MiB: up to 2.5% more expert slots, and perhaps more while it draws | estimated | none in the code |

The numbers are from December 28, 2026, those of the draft model from January 1, 2027. [Before measuring](measuring.md#before-measuring),
check the PCIe link and the desktop.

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
