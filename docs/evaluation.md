# How often the model answers right

Measured with [`bench/eval.py`](../bench/eval.py) through the server, to see whether the quantization and the other
approximations of this server cost the model any of its ability, and what it is weak at.

## GPQA Diamond

**84.3%: 167 of 198 questions** (95% interval: 78.6 to 88.7). The model card has 86.9, about 5 questions more, which is within
the interval. So there is no sign of a large loss, but one run cannot rule out one of a few points. The model card does not say
which reasoning effort and which limit on the length its score is from.

2026-12-30, commit 97da2be, RTX 5060 Ti 16 GB. One answer per question, `reasoning_effort` high, temperature 1.0, top-p 0.95,
top-k 20, at most 32,768 tokens per answer. The server had its default settings (`w8a8`, int4 experts, KV cache in bf16,
`--output-vocab ko-en`) except for `--max-model-len 65536`.

### Answers that were cut off

18 of the 31 misses are answers that reached the limit of 32,768 tokens, and count as wrong. Their ends show no
repetition: the model was still reasoning. The model card recommends up to 262,144 tokens for the reasoning, so a higher
limit may raise the score. How much has not been measured.

| Tokens of the answer | Questions | Right |
|---|---|---|
| up to 999 | 83 | 79 |
| 1,000 to 2,999 | 46 | 44 |
| 3,000 to 9,999 | 30 | 27 |
| 10,000 to 32,767 | 21 | 17 |
| cut off at 32,768 | 18 | 0 |

Of the 180 answers that were complete, 167 are right (92.8%). That is not an estimate of the score without a limit, as the
questions left out are the hard ones.

### Subjects

| | Right | Cut off | Wrong answer |
|---|---|---|---|
| Physics | 82 of 86 (95%) | 1 | 3 |
| Chemistry | 71 of 93 (76%) | 15 | 7 |
| Biology | 14 of 19 (74%) | 2 | 3 |

Chemistry is the weak one, mostly because of the limit. In many of the answers that were cut off the model works out the shape
of a molecule in coordinates, or goes back and forth about the rules of nomenclature or the product of a reaction. Biology has too
few questions to tell.

### Time

An answer has 6,275 tokens on average, but half of them have less than about 1,300. With 8 requests at once the last 178
questions took 65 minutes, at 291 tok/s. The KV cache (131,072 tokens for all requests) ran out at times, and requests were
preempted and computed again. Longer answers would make that more frequent.

## Programming

Only a trial so far: the programs for 14 of 20 problems of LiveCodeBench pass all tests (95% interval: 48 to 86). The set is its
newest 175 problems, of contests from January to April 2025, so the model may have seen them. Same settings as above.

| | Right | Cut off | Wrong program |
|---|---|---|---|
| Easy | 5 of 5 | 0 | 0 |
| Medium | 7 of 8 | 0 | 1 |
| Hard | 2 of 7 | 4 | 1 |

All of the set has more hard problems (46%) than these 20 (35%), so its score is likely to be lower. Both wrong programs fail
the first example of their problem, though the answers say that they reproduce it. An answer has 11,585 tokens on average.

The programs run locked up, without access to files or the network ([`bench/coding.py`](../bench/coding.py)). Most problems have
more than 40 tests, but some only 2.

## Korean

Only a trial so far: 18 of 20 questions of KMMLU right (95% interval: 70 to 97), none cut off, 2,751 tokens per answer on
average. That is too few to say more. KMMLU is old and public and has some wrong keys, so it is for comparing settings rather
than for its score.

KMMLU-Pro needs a Hugging Face login that has accepted its terms. `bench/eval.py` has a loader for it, which has not been tried
on the real file yet.

## Not measured yet

- The other 155 problems of LiveCodeBench (about 2 hours).
- The questions that were cut off, 18 of GPQA and 4 of LiveCodeBench, with a higher limit.
- Several answers per question (`--repeats`), which show how much of a result is chance.
- The same questions with `--weight-dtype bf16` or `--output-vocab all`, question by question (`--compare`). The experts stay
  in int4 with both.
- Other reasoning efforts, KMMLU-Pro, following instructions, and images.

## Running it

```bash
uv run qwen4-cutile --max-model-len 65536
uv run python bench/eval.py gpqa
uv run python bench/eval.py --report bench/results/eval-gpqa-high.jsonl
```

A run that was stopped goes on where it was. The answers are in `bench/results/`, which is not in git: they may quote the
questions, and the authors of GPQA ask not to put those online.
