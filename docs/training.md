# Fine-tuning the draft model

`qwen4_cutile.training` trains the [DFlash2 draft model](optimizations.md#a-draft-model-dflash2) on the main model's own answers, so
that more of its drafts are accepted. It uses cuTile kernels and the runtime only, like serving. The server does not import it.

```bash
T="systemd-run --user --scope -p MemoryMax=26G uv run python -m qwen4_cutile.training"
$T prompts --count 2000 --out data/prompts.jsonl --held-out bench/draft_prompts.json
$T collect --prompts data/prompts.jsonl --out data/ko --tokens 1000000 --held-out bench/draft_prompts.json
$T check --data data/ko                              # the training pass against serving's
$T train --data data/ko --out models/dflash2-ko
systemd-run --user --scope -p MemoryMax=26G uv run python bench/drafts.py --draft-model models/dflash2-ko --tag ko
```

Stop the server first. `prompts` and `collect` go on where they stopped; `train` begins anew.

| File | What it does |
|---|---|
| `collect.py` | prompts written by the main model; its answers with the projected hidden states and the 20 likely tokens per position |
| `data.py` | the data on disk, and batches of it |
| `kernels.py` | backward passes, losses, Adam |
| `model.py` | forward and backward pass of the draft model; checkpoints in the format it came in |
| `train.py` | the loop, validation, and the comparison with serving |

- **Forward** uses serving's norm and convolution kernels, with f32 weights. 256 positions of several answers are a batch and share
  the keys and values of their contexts. Four batches are an update.
- **Backward** is written by hand. `tests/training/test_model.py` compares it with finite differences of a numpy version, for every
  weight.
- **Loss**: cross entropy of the draft model's output (over the 64K tokens of the [draft head](optimizations.md#draft-head)) and of
  the choice among its 16 candidates, against the probabilities that the main model samples with. A draft counts as much as it is
  reached: by the probability that those before it are accepted, at least 0.1.
- **Frozen**: `fc` and `hidden_norm`, as the stored states are projected already, and the main model's embedding and head. The
  selector's two tables have a lower learning rate, and rows of tokens that do not occur stay as they are.
- **Validation**: one in 20 prompts. The moving average of the weights with the most expected tokens per step is saved.

Measured on an RTX 5060 Ti (January 1, 2027):

| | |
|---|---|
| Collecting | 388 tok/s, 4.3 KB of disk per token of the prompts and answers |
| Training | 1.23 s per update of 1,024 positions: 20 minutes for an epoch of 1 million tokens |
| GPU memory | 13.1 GB at most |
| The same first draft as serving (int8 weights) | 99.6% of 256 positions |

## Results

**Not worth using: +3% tokens per step in Korean, and less in English and code.** The aim was 10% in Korean, with at most 2% lost in
English and code. Trained on 1 million tokens of answers (1,369 prompts, mostly Korean, without reasoning; 1 in 20 for validation), one epoch, with two
learning rates (`--lr`). Tokens per step, simulated by `bench/drafts.py` on prompts that were not trained on (January 1, 2027); the
outputs are the same for all three models, and the intervals are 95%, paired by prompt:

| | Prompts | Original | 3e-5 | 1e-4 | 1e-4 against the original |
|---|---|---|---|---|---|
| Korean | 32 | 1.853 | 1.883 | 1.914 | +3.3% (+2.3 to +4.3) |
| Korean, reasoning | 8 | 2.080 | 2.051 | 2.040 | -1.9% (-2.9 to -0.9) |
| English | 8 | 2.335 | 2.278 | 2.268 | -2.9% (-5.3 to -0.7) |
| Code | 8 | 3.804 | 3.731 | 3.731 | -1.9% (-3.3 to -0.5) |
| Math | 6 | 3.799 | 3.781 | 3.833 | +0.9% (-2.3 to +5.9) |

- **The threshold hides a part of it.** The trained models are less overconfident, so fewer drafts reach the probability of 0.3
  that they are verified from: 1.82 instead of 2.32 per step in Korean. From 0.2 it is 2.35 drafts and 1.971 tokens per step, 6.4%
  more than the original at 0.3. 0.2 was picked on these same prompts.
- **No threshold gets to 10%**: with all 7 drafts verified it is 2.015 tokens per step, 8.7% more than the original at 0.3.
- **More training may give more.** Expected tokens per step in validation went from 2.393 to 2.484 (3e-5) and 2.539 (1e-4), and was
  still rising slowly late in the epoch. About 80% of it was there after half of the epoch. More data or epochs were not tried.
- **The speed** (tok/s) was not measured.
