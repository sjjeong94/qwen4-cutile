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

Measured on an RTX 5060 Ti (January 1, 2027, 60,000 tokens of answers):

| | |
|---|---|
| Collecting | 384 tok/s, 4.3 KB of disk per token of the prompts and answers |
| Training | 1.23 s per update of 1,024 positions: 20 minutes for an epoch of 1 million tokens |
| GPU memory | 13.1 GB at most |
| The same first draft as serving (int8 weights) | 99.2% of 256 positions |

60,000 tokens did not change how many drafts are accepted in validation. Whether more do is open.
