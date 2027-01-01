# How often the model answers right

Measured with [`bench/eval.py`](../bench/eval.py) through the server, to see whether the quantization and the other
approximations of this server cost the model any of its ability, and what it is weak at.

| Set | Right | 95% interval | Model card |
|---|---|---|---|
| [GPQA Diamond](#gpqa-diamond) | 87.9% of 198 | 82.6 to 91.7 | 86.9 |
| [LiveCodeBench](#programming), newest problems | 65.1% of 175 | 57.8 to 71.8 | not the same problems |
| [KMMLU](#korean) | 82.0% of 500 | 78.4 to 85.1 | not compared |
| [MMMU-Pro](#pictures) | 73.2% of 500 | 69.2 to 76.9 | none |

There is no sign of a large loss on GPQA, the only set with a score to compare with. Known weakness: [broken Korean](#broken-korean) in
some long answers. Also: [what is not measured yet](#not-measured-yet) and [how to run it](#running-it).

## GPQA Diamond

**87.9%: 174 of 198 questions** (95% interval: 82.6 to 91.7), with at most 62,720 tokens per answer. The model card has 86.9,
which is within the interval. So there is no sign of a large loss, but one run cannot rule out one of a few points. The model
card does not say which reasoning effort and which limit on the length its score is from.

2026-12-31, commit 5b53e57, RTX 5060 Ti 16 GB. One answer per question, `reasoning_effort` high, temperature 1.0, top-p 0.95,
top-k 20. The server had its default settings (`w8a8`, int4 experts, KV cache in bf16, `--output-vocab ko-en`) except for
`--max-model-len 65536`. The limit is what that leaves after the longest prompt (2,807 tokens).

### The limit on the length

A run on 2026-12-30 (commit 97da2be) had the same settings and seeds, but the default limit of 32,768 tokens per answer:

| At most | Right | Cut off | Wrong answer | Tokens per answer |
|---|---|---|---|---|
| 32,768 tokens | 167 (84.3%) | 18 | 13 | 6,275 |
| 62,720 tokens | 174 (87.9%) | 8 | 16 | 8,297 |

Of the 18 questions that were cut off at 32,768 tokens, 7 became right, 3 wrong, and 8 were cut off again. Of the other 180,
one became right and one wrong. Question by question that is 8 better and 1 worse (p = 0.04), from one run each.

An answer that is cut off counts as wrong. With all of the last 8 right the score would be 91.9%, but some of them end in
guesses that lead nowhere, so a still higher limit is likely to give less. The model card recommends up to 262,144 tokens for
the reasoning.

With the limit of 62,720:

| Tokens of the answer | Questions | Right |
|---|---|---|
| up to 999 | 84 | 80 |
| 1,000 to 2,999 | 44 | 43 |
| 3,000 to 9,999 | 30 | 26 |
| 10,000 to 32,767 | 19 | 16 |
| 32,768 to 62,719 | 13 | 9 |
| cut off at 62,720 | 8 | 0 |

### Subjects

| | Right | Cut off | Wrong answer | Right with 32,768 |
|---|---|---|---|---|
| Physics | 82 of 86 (95%) | 0 | 4 | 82 |
| Chemistry | 78 of 93 (84%) | 6 | 9 | 71 |
| Biology | 14 of 19 (74%) | 2 | 3 | 14 |

Chemistry gains the most from the higher limit, and is still weaker than physics. In many of the long answers the model works
out the shape of a molecule in coordinates, or goes back and forth about the rules of nomenclature or the product of a
reaction. Biology has too few questions to tell.

### Time

98 minutes for the 198 questions with 8 requests at once, at 280 tok/s. Half of the answers have less than about 1,300 tokens.
The KV cache (131,072 tokens for all requests) ran out at times: requests were preempted 76 times and computed again. With
the limit of 32,768 the last 178 questions took 65 minutes, at 291 tok/s.

## Programming

**65.1%: the programs for 114 of 175 problems** of LiveCodeBench pass all tests (95% interval: 57.8 to 71.8). The set is its
newest problems, of contests from January to April 2025, so the model may have seen them. There is no score of the original
model on the same problems to compare with, so this does not tell what the quantization costs.

2026-12-31, commit 5b53e57. Same settings as above, with at most 62,720 tokens per answer.

| | Right | Cut off | Wrong program | Tokens per answer |
|---|---|---|---|---|
| Easy | 43 of 43 (100%) | 0 | 0 | 188 |
| Medium | 38 of 52 (73%) | 2 | 12 | 11,672 |
| Hard | 33 of 80 (41%) | 31 | 16 | 38,994 |
| All | 114 of 175 (65%) | 33 | 28 | 21,341 |

More than half of the misses are answers that were cut off while the model was still reasoning. Of the 28 wrong programs, 23
put out something wrong and 5 ended with an error; none ran out of time. 15 of them fail the first test already. Five of the
short ones were read and graded again: all are mistakes of the model, such as a length that is one too small.

A trial of 20 of these problems on 2026-12-30 with at most 32,768 tokens had 14 right, and the same 14 are right with the higher
limit. Of its 4 answers that were cut off, 3 were cut off again and one became a wrong program.

It took 3 hours and 54 minutes with 8 requests at once, at 267 tok/s, with 282 preemptions.

The programs run locked up, without access to files or the network ([`bench/coding.py`](../bench/coding.py)). Most problems have
more than 40 tests, but some only 2.

## Korean

**82.0%: 410 of 500 questions** of KMMLU (95% interval: 78.4 to 85.1). KMMLU is old and public and has some wrong keys, so it is
for comparing settings rather than for its score. The questions are the first 500 of the fixed random order, from all 45
subjects, with at most 22 of one: too few to compare subjects.

2026-12-31, commit 5b53e57. Same settings as above, with at most 62,720 tokens per answer.

| Tokens of the answer | Questions | Right |
|---|---|---|
| up to 999 | 334 | 304 |
| 1,000 to 2,999 | 74 | 55 |
| 3,000 to 9,999 | 47 | 32 |
| 10,000 to 32,767 | 32 | 15 |
| 32,768 to 62,719 | 8 | 4 |
| cut off at 62,720 | 5 | 0 |

An answer has 3,570 tokens on average, and half of them have less than about 500. It took 1 hour and 46 minutes with 8 requests
at once, at 279 tok/s, with 45 preemptions. The 20 questions of a trial on 2026-12-30, with at most 32,768 tokens, had 18 right
in both runs.

### N-gram table in int4

**71.3 instead of 72.8% of 2,000 questions** with the int4 table, the default since, against `--ngram-dtype bf16` ([what it is](memory.md#n-gram-table-in-int4)): 112 better, 141
worse, a difference of -1.5 points (95% interval: -3.0 to +0.1, p = 0.08). It may be chance, but a loss of up to 3 points is not ruled out.

The other results on this page are with the bf16 table.

2027-01-01, commit 96681f4 with the int4 table added. Reasoning off, at most 4,096 tokens per answer, so the scores cannot be compared with
the one above. The set was extended after the first 500 questions (76.4 and 73.2%); the 1,500 new ones alone have 71.5 and 70.7% (p = 0.37).

### Broken Korean

- **Endless repetition**: 4 of the 5 answers that were cut off fall into repeating one piece of text during the reasoning, such as
  "¿ ¿ ¿", "Apa Apa" or "specialize specialize", and never leave it. It begins where the model tries to recall a Korean name or
  the text of a law. A search for such endings found none in the answers to GPQA and LiveCodeBench.
- **English words inside Korean text**: "지게 personnel(작업자)", "과전류 flowing으로", "최소ized". 64 of the 500 answers have
  lower-case English letters right after Korean ones, but that also counts normal spellings.

`--output-vocab ko-en` was a suspect, because where the model would pick a token with Chinese characters, it has to take another
one. The same 500 questions with `--output-vocab all` (commit 595f127) do not support that:

| | `ko-en` | `all` |
|---|---|---|
| Right | 410 (82.0%) | 400 (80.0%) |
| Cut off at 62,720 tokens | 5 | 8 |
| Endless repetition | 4 | 3 |
| English glued to Korean in the final answer | 34 | 39 |
| Chinese characters in the final answer | 0 | 200 |
| Speed | 279 tok/s | 227 tok/s |
| Preemptions | 45 | 83 |

- With `all`, 19 questions are better and 29 worse, which may be chance (p = 0.19).
- Two questions fall into repetition with both. The other two of `ko-en` are right with `all`, and a new one repeats.
- The row about English uses a narrower rule than the 64 above, the same for both runs.
- The 200 answers with Chinese characters include normal notes such as "정방정계(四方晶系)", but also Chinese inside Korean text,
  such as "其特征을" and "成本高해".

So `ko-en` stays the default: it keeps Chinese out, was faster, and shows no loss of right answers. The cause is still not known.
The quantization of the weights, the server's own code (such as speculative decoding) and the model itself are left. With all 4
repeating answers right the score with `ko-en` would be 82.8%; whether the mixed language costs right answers is not known.

### KMMLU-Pro

KMMLU-Pro needs a Hugging Face login that has accepted its terms. `bench/eval.py` has a loader for it, which has not been tried
on the real file yet.

## Pictures

**73.2%: 366 of 500 questions** of MMMU-Pro (95% interval: 69.2 to 76.9): college level, multiple choice, with a picture or several
that the question cannot be answered without. Guessing would give 13.6%. The questions are the first 500 of the fixed random
order, of 1,730. The model card has no score for MMMU-Pro, so this does not tell what the quantization costs.

2026-12-31, commit 798faf6. Same settings as above, but at most 57,344 tokens per answer, which leaves room for the longest
prompt of the whole set (about 7,600 tokens with its pictures). An image has at most 4,096 tokens, the server's default.

| | Right |
|---|---|
| Business | 66 of 73 (90%) |
| Science | 60 of 80 (75%) |
| Tech & Engineering | 91 of 122 (75%) |
| Health & Medicine | 62 of 90 (69%) |
| Art & Design | 44 of 67 (66%) |
| Humanities & Social Science | 43 of 68 (63%) |

No answer was cut off, was without a choice, or ended in repetition. Questions with several pictures do about as well (34 of
45) as those with one (332 of 455).

Eight wrong answers to questions with one picture, chosen at random, were compared with their pictures. In 3 the model
misread the picture: it counted 7 cases in a chart instead of 10, and took wrong heights from a histogram and wrong places from
an anatomical drawing. 4 are about knowledge or interpretation, some with a debatable key, and in one the key looks wrong. That is
too few for shares of all 134.

An answer has 1,922 tokens on average, and half of them have less than about 1,000. The last 480 questions took 50 minutes with 8
requests at once, at 308 tok/s, without preemptions.

## Not measured yet

- The questions that were cut off, with a limit above 62,720 tokens: 8 of GPQA and 33 of LiveCodeBench.
- Questions of KMMLU with `--weight-dtype bf16` and with `--no-speculative`, to find the cause of the broken Korean.
- Several answers per question (`--repeats`), which show how much of a result is chance.
- The other sets with `--weight-dtype bf16`, question by question (`--compare`). The experts stay in int4 with it.
- The other 1,230 questions of MMMU-Pro (about 2 hours).
- Other reasoning efforts, KMMLU-Pro, and following instructions.

## Running it

```bash
uv run qwen4-cutile --max-model-len 65536
uv run python bench/eval.py gpqa --max-tokens 62720 --tag len65536
uv run python bench/eval.py livecodebench --max-tokens 62720 --tag len65536
uv run python bench/eval.py kmmlu --limit 500 --max-tokens 62720 --tag len65536
uv run --with pyarrow python bench/eval.py mmmu-pro --limit 500 --max-tokens 57344 --tag len65536
uv run python bench/eval.py --report bench/results/eval-gpqa-high-len65536.jsonl

# KMMLU with every language allowed, compared with the default
uv run qwen4-cutile --max-model-len 65536 --output-vocab all
uv run python bench/eval.py kmmlu --limit 500 --max-tokens 62720 --tag len65536-vocab-all
uv run python bench/eval.py --compare bench/results/eval-kmmlu-high-len65536.jsonl \
    bench/results/eval-kmmlu-high-len65536-vocab-all.jsonl
```

A run that was stopped goes on where it was. The answers are in `bench/results/`, which is not in git: they may quote the
questions, and the authors of GPQA ask not to put those online.
