# Speculative decoding

Several tokens are drafted, and the main model verifies them together with the last token in one step. Drafts change the speed and
not the output. They come from the checkpoint's MTP layer or from a draft model, and from the request's own text. Part of the
[optimizations](optimizations.md). How to read the numbers: [measuring.md](measuring.md).

| Drafts from | Use it for | Option |
|---|---|---|
| [MTP](#mtp) | the default; the fastest with 8 requests | |
| [DFlash2](#dflash2), a model of its own | 1 or 2 requests, most of all code and math | `--draft dflash2` |
| - [fine-tuned on Korean](training.md#results) | the same, in Korean as well | `--draft-model` |
| [Copies of the request's own text](#prompt-lookup) | editing and correcting text, with either of them | on; off with `--no-prompt-lookup` |
| [hl-drafter](#hl-drafter), counts of what the model has put out before | one request, with either of them | `--hl-tables` |

## MTP

Code: `mtp_step` and `rollback` in `model/qwen4.py`, `_draft` in `engine/engine.py`.

The checkpoint's multi-token prediction layer drafts up to 3 tokens per step (the second and third from
its own output). The main model verifies them together with the last token in one step.

- **Every draft is verified**, so MTP changes speed and not the sampled tokens.
- **Rollback is cheap**: a verify step saves what the recurrent states need to be
  [recomputed](memory.md#memory-that-is-only-sometimes-used) up to the last accepted token, with one small kernel per layer.
- **With up to 8 requests**, and never more than 16 tokens in a step ([below](#several-requests)).
- The MTP layer's experts share the expert cache, so they leave it when MTP is not used.

| One request, greedy | tok/s |
|---|---|
| No MTP | 73 |
| 1 draft | 104 |
| 2 drafts | 115 |

### How many drafts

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

### Several requests

Code: `_max_drafts` and `_room` in `engine/engine.py`, `decode_tokens` in `model/qwen4.py`.

For some time only 1 or 2 requests got drafts: 4 were slower with them (168 vs 176 tok/s). Every request that verified
drafts took memory from the expert cache, every combination of draft counts needed a graph of its own, and steps of more
than 16 tokens leave the decode path. Now the states are saved [in free slots](memory.md#memory-that-is-only-sometimes-used), a
[graph](decode.md#cuda-graphs) serves all combinations of a size, and a step gets as many drafts as fit into 16 tokens, at most 8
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

### Drafts with a small expert cache

Code: `DRAFT_SLOTS` in `model/qwen4.py`, `SURE_P` in `engine/engine.py`.

With [less GPU memory](memory.md#less-gpu-memory) the experts of one request's drafts push out those that the next tokens of the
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
128 and 123 -> 130. (Decode only, on 6 to 8 prompts, so not to be compared with [the table for less GPU memory](memory.md#less-gpu-memory).)

## DFlash2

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
  step projects and adds them up as it goes, also in the [graphs](decode.md#cuda-graphs). The draft model keeps keys and values for the
  last 2,048 tokens of 8 requests.
- **After a prefix cache hit** it knows only the tokens since then, as its context is not in the cache. A request beyond the 8th
  has none until another one ends. Both can only lower the number of accepted drafts.
- **One graph for all passes**: up to 16 rows, whatever requests they belong to. Later tokens of a block do not change earlier
  ones, so with more requests the blocks are shorter.
- **The last choice is made on the host**: 16 candidates per token from the [draft head](#draft-head), scored with tables that
  stay in RAM (0.25 GB).
- **Memory**: about 130 expert slots less than with the MTP (7,809 and 7,937).

### Fine-tuned draft models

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

## Prompt lookup

Code: `engine/prompt_lookup.py`, `_copies` and `_draft` in `engine/engine.py`. Off with `--no-prompt-lookup`.

Edited code, corrected documents and quotes repeat long parts of the request's own text. If its last 8 tokens or more
occurred before, in the prompt or in the output, the tokens that followed there are drafts for the next step: as many
as [fit](#several-requests), 15 for one request and 7 for each of two, or half of that after a short match.

- **The MTP has a say.** A copy is used only if it starts with the token that the MTP drafts. So text that repeats
  nothing is as fast as without copies.
- **Copies are verified like any draft**, so the output tokens stay the same: also with sampling, penalties, several
  requests, and past the length at which attention becomes [sparse](long-contexts.md#attention-over-selected-keys).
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

## hl-drafter

Code: `engine/hl.py`, `_uses_hl`, `_draft_hl` and `_draft_block` in `engine/engine.py`. Off unless `--hl-tables` names its table file.

[hl-drafter](https://github.com/sjjeong94/hl-drafter) drafts from counts of the model's recorded outputs and from the request's own text,
without a neural network. While one request runs, it takes the place of [prompt lookup](#prompt-lookup):

- **The likelier token wins.** For each place, counted rates say how often the MTP (or DFlash2) and hl-drafter are right when they
  give these probabilities. Where the two part, hl-drafter goes on alone.
- **Fewer MTP passes.** If the MTP's first token is the expected one and the next is at least 80% certain, there is no second pass (1.2 ms).
- **N-gram rows are read once**, for the tokens it expects, while the GPU drafts. They are read again only if other tokens are drafted.
- **With more requests** the engine drafts as without it: the thresholds were measured for one.

| Greedy, in turns in one engine | Without | With | Speed (95% interval) |
|---|---|---|---|
| One request, MTP, 70 prompts | 172.8 tok/s | 187.2 tok/s | 1.092 (1.080 to 1.104) |
| One request, DFlash2, 70 prompts | 197.1 tok/s | 203.7 tok/s | 1.042 (1.031 to 1.053) |
| 8 requests, MTP | 341.7 tok/s | 345.5 tok/s | 1.01 |
| 8 requests, DFlash2 | 331.0 tok/s | 338.5 tok/s | 1.02 |

Most in JSON (15% and 9%), least in prose (6% and 0%). The output tokens were the same for all 70 prompts, and for 14 others at
temperature 1. Measured with `eval/compare_qwen4_cutile.py` in hl-drafter.

It needs the Python package and a table file, neither of which is published yet. In hl-drafter's directory, `hl fit` and `hl guide` make the
file, and this makes and installs the package:

```
uvx maturin build --release -m bindings/python/Cargo.toml -o dist
uv pip install --python ../qwen4-cutile/.venv/bin/python dist/*.whl
```

## Draft head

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

## Acceptance and speed

`bench/draft_speed.py acceptance`: made-up drafts, each right with a given probability if those before it were, and a fixed
number of them verified (12 prompts of all kinds, 120 tokens each; tok/s):

| Verified per step | 0% right | 50% | 80% | 100% |
|---|---|---|---|---|
| 0 | 82 | | | |
| 1 | 70 | 106 | 129 | 145 |
| 3 | 62 | 117 | 183 | 248 |
| 7 | 53 | 106 | 212 | 403 |

- **With as many drafts verified, the speed is nearly proportional to the tokens per step.** Over the [62
  prompts](training.md#why-it-is-faster) of a comparison the correlation of the two is 0.99; that of the speed with the share of
  verified drafts that are accepted is 0.94.
- **Cost**: about 0.85 ms of a 15 ms step for each verified draft, and 0.7 ms if one is rejected. A single draft pays from about
  16% on.
