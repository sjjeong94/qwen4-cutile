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

**Trained with `--lr 1e-4`, one request in Korean is 7.8% faster, and nothing else was measurably slower.** About 5% are from the
model; the rest the original would probably get from a higher `DFLASH2_MIN_P` too. One epoch of 1 million tokens of answers (1,369
prompts, mostly Korean, without reasoning; 1 in 20 for validation). The server drafts with the MTP by default,
and `--draft dflash2` takes the original unless `--draft-model` names another.

Decoding speed of one request on prompts that were not trained on, all with the same output (January 1, 2027; 200 tokens each,
temperature 1, `output_vocab="all"`, no prompt lookup). The recorded drafts of each model were given to the same engine, which also
ran the draft model. 95% intervals, paired by prompt:

| | Prompts | Original, tok/s | 1e-4, tok/s | Speed | Tokens per step |
|---|---|---|---|---|---|
| Korean | 32 | 122.7 | 132.3 | +7.8% (+6.4 to +9.1) | +3.3% |
| Korean, reasoning | 8 | 136.7 | 138.0 | +0.9% (-0.6 to +2.3) | -1.9% |
| English | 8 | 148.1 | 148.4 | +0.2% (-3.7 to +3.5) | -3.0% |
| Code | 8 | 206.5 | 208.8 | +1.1% (-1.5 to +3.3) | -1.8% |
| Math | 6 | 214.1 | 220.6 | +3.0% (+0.1 to +6.9) | +1.1% |

- **Tokens per step alone mislead** between models. The trained one is less overconfident, so it has fewer drafts verified that
  would be rejected (1.81 instead of 2.32 per step in Korean), and its steps are shorter: 14.4 instead of 15.0 ms.
- **The threshold**: 0.2 is slower than 0.3 with the trained model (130.2 tok/s in Korean). Estimated from the step times, the
  original would reach 127 tok/s in Korean at 0.5, but lose 3% in English.
- **The learning rate**: 3e-5 gave 1.7% fewer tokens per step in Korean than 1e-4 (simulated by `bench/drafts.py`).
- **Open**: follow-up turns of a chat, see [below](#against-the-mtp). More training may give more: in validation the
  expected tokens per step went from 2.393 to 2.539, and were still rising slowly late in the epoch.

With the server's settings, `--output-vocab ko-en` included, but no prefix cache (`bench/draft_speed.py models`): tok/s in Korean with
the prompts' time, and the speed against the original. 160 tokens per answer, each prompt with two seeds, the same output:

| Requests at a time | Korean, tok/s | Korean | Korean, reasoning | English | Code |
|---|---|---|---|---|---|
| 1 | 119.1 -> 127.9 | +7.4% (+6.3 to +8.6) | +1.7% (-0.2 to +3.8) | +3.0% (+0.6 to +5.4) | +0.1% (-1.3 to +1.4) |
| 2 | 181.3 -> 195.2 | +7.6% (+6.4 to +8.9) | +2.0% (+0.9 to +3.2) | +1.7% (+1.6 to +1.8) | +1.2% (-1.2 to +3.7) |
| 4 | 267.8 -> 284.1 | +6.1% (+4.6 to +7.9) | +2.3% (+0.1 to +4.7) | +0.7% (+0.2 to +1.2) | +0.3% (-2.2 to +2.9) |
| 8 | 386.9 -> 401.7 | +3.8% (+0.2 to +8.1) | +1.8% (-1.4 to +5.1) | -0.3% (-3.7 to +3.1) | +0.2% (-6.3 to +7.1) |

Outside Korean there are only 8 prompts of a kind, so 1 or 2% there are not certain. With 8 requests each has one draft verified
per step, so the draft model matters less. To use it: `--draft dflash2 --draft-model models/dflash2-ko-lr1e-4`. The weights are not in
git.

### Against the MTP

**Faster than the MTP with 1 or 2 requests, the same with 4, slower with 8**, so the MTP stays the server's default. Measured by
`bench/draft_speed.py mtp` with the same prompts and settings as the table above, each engine started twice, the same output
(January 1, 2027). Speed of the model trained with 1e-4 against the MTP:

| Requests at a time | Korean, tok/s | Korean | Korean, reasoning | English | Code |
|---|---|---|---|---|---|
| 1 | 125.3 -> 128.7 | +2.7% (+1.2 to +4.6) | +7.0% (+3.6 to +10.6) | +8.9% (+8.4 to +9.4) | +20.4% (+17.5 to +23.4) |
| 2 | 192.6 -> 195.6 | +1.6% (+0.5 to +2.9) | +4.9% (+1.8 to +8.3) | +5.4% (+5.2 to +5.6) | +9.3% (+8.2 to +10.4) |
| 4 | 287.1 -> 283.4 | -1.3% (-2.4 to -0.2) | +0.5% (-2.0 to +3.1) | +0.9% (+0.7 to +1.0) | -0.3% (-0.8 to +0.3) |
| 8 | 414.4 -> 397.6 | -4.1% (-4.9 to -3.2) | -1.9% (-4.6 to +0.9) | -2.5% (-3.4 to -1.6) | +0.4% (-0.1 to +0.8) |

- **Korean** is where the training decides: the original has 119.1 tok/s with one request (from the table above, another run), less
  than the MTP.
- **With 8 requests** each has one draft verified per step, so a block of 7 is of no use, and there are 149 expert slots less
  (8,131 and 8,280).
- **Not measured: follow-up turns of a chat.** The prefix cache was off. After a hit in it the draft model knows only the tokens
  since then, which can lower its acceptance.

### Acceptance and speed

`bench/draft_speed.py acceptance`: made-up drafts, each right with a given probability if those before it were, and a fixed
number of them verified (12 prompts of all kinds, 120 tokens each; tok/s):

| Verified per step | 0% right | 50% | 80% | 100% |
|---|---|---|---|---|
| 0 | 82 | | | |
| 1 | 70 | 106 | 129 | 145 |
| 3 | 62 | 117 | 183 | 248 |
| 7 | 53 | 106 | 212 | 403 |

- **With as many drafts verified, the speed is nearly proportional to the tokens per step.** Over the 62 prompts above the
  correlation of the two is 0.99; that of the speed with the share of verified drafts that are accepted is 0.94.
- **Cost**: about 0.85 ms of a 15 ms step for each verified draft, and 0.7 ms if one is rejected. A single draft pays from about 16%
  on.
