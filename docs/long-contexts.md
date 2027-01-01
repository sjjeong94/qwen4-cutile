# Long contexts

Attention over more than 2,051 tokens, the KV cache, and what the model finds in long documents. Part of the
[optimizations](optimizations.md). How to read the numbers: [measuring.md](measuring.md).

## Attention over selected keys

Code: `kernels/indexer.py`, `kernels/attention.py`.

Past 2,051 tokens the model's own indexer lets a query attend to only 512 groups of 4 keys, plus its
incomplete group.

- **Decode gathers only the selected keys** (`attention_decode_sparse`). The selection is spread over
  nearly all KV blocks, so skipping unselected blocks saved nothing; reading a list of keys did. One
  token at 30K context: 0.17 -> 0.04 ms per layer.
- **In prefill, 4 neighbouring queries share the keys that any of them selected**
  ([below](#queries-that-share-their-keys)). Before the selection starts, 32 queries at a time read all keys.
- **Prefill scores are GEMMs** over 32 queries x 64 groups instead of per-token kernels. A 2048-token
  chunk at 30K context: 36 -> 7.8 ms per layer, selection included.
- **No sort**: the 512th best score is searched on the scores' bits ([below](#selecting-the-keys)).
- **Short contexts skip the selection**; only the indexer keys are stored.

### Selecting the keys

In long prompts, two kernels spent most of their time on the selection rather than on attention:

- **Finding the 512th best score** (`_indexer_select`) bisected the 31 bits of the score and read all scores of
  the token 33 times. In real prompts the threshold lies within about two octaves of the largest score, so the
  search starts there and counts 8 thresholds per pass. When at most 1,024 groups are left, they are gathered
  and searched alone: about 4 passes. Same groups, ties included; if ties leave more, it works as before.
- **The mask of prefill attention** was gathered per (query, key) and took 45% of the kernel. One load per tile instead
  made attention over a 28K prompt 1.90 instead of 2.36 s. (That kernel has made way for the one
  [below](#queries-that-share-their-keys).)
- **Scores of 1,024 tokens at a time** (`mask_parts` in `model/batch.py`), as fast as 4,096 at once with a
  quarter of the memory: 134 MB instead of 537 MB at 128K tokens. The memory plan now counts what grows
  with `--max-model-len`.

| | Before | Now |
|---|---|---|
| Selection for 4,096 tokens at 28K tokens, per layer | 15.6 ms | 4.2 ms |
| The same at 123K tokens | 71.4 ms | 16.0 ms |
| 28K prompt, time to first token | 12.2 s | 11.0 s |
| 62K prompt | 33.9 s | 29.6 s |
| 126K prompt | 90.9 s | 76.8 s |
| Decode after the 126K prompt | 38 tok/s | 46 tok/s |
| Lowest free GPU memory after it | 60 MiB | 640 MiB |

(62K and 126K with `--max-model-len 131072`.) The output tokens are the same as before, and a number hidden in the
text was found at every length.

Two results against larger changes. Leaving out the softmax's exponentials altogether, which is what
FlashAttention-4 speeds up on data center GPUs, makes `_attn_prefill` 0.6% faster. FlashAttention-4 itself (4.0.0b45)
takes 11.8 ms for 2,048 queries over 26K keys without a mask, `_attn_prefill` 12.5 ms.

### Queries that share their keys

Code: `_shared_keys` and `_attn_prefill_sparse` in `kernels/attention.py`.

Attention is fast when many queries use each key that is read. Prefill used to compute 32 neighbouring queries at a time
and to skip slices of 32 keys that none of them selected. But every query selects its own 512 groups, so a tile of 32
read more and more: 6 times the keys of one query at 12K tokens of context, 11.5 times at 61K.

Now a block has 4 queries, with all 8 heads that use the same keys. Together 4 queries select 1.6 to 1.9 times the
groups of one, however long the context is. A small kernel first lists these groups, with a bit for each (query, key).

| Attention over 4,096 tokens (10 layers) | Before | Now |
|---|---|---|
| after 4K tokens of context | 147 ms | 82 ms |
| 12K | 305 ms | 90 ms |
| 28K | 433 ms | 89 ms |
| 61K | 709 ms | 107 ms |
| 118K | 1,064 ms | 118 ms |

| Time to first token | Before | Now |
|---|---|---|
| 8,188 tokens | 1.79 s | 1.71 s |
| 16,000 | 3.85 s | 3.46 s |
| 28,000 | 7.58 s | 6.18 s |
| 126,000 (`--max-model-len 131072`) | 55.7 s | 34.8 s |
| 250,000 (`--kv-offload --max-model-len 262144`) | 178 s | 110 s |

- **A tile load per group.** An earlier attempt with a list of keys gathered them row by row, which took three times as
  long, and was dropped.
- **8 blocks per SM**: 93 ms per 4,096 tokens at 28K, with 4 blocks 166. The kernel for 32 queries is fastest with 2.
- **NVFP4 is unpacked for 8 groups at once**: 163 ms, one group at a time 278.
- 2 or 8 queries per block and 4 or 16 groups per tile were slower.
- **Which tiles**: all with a query that sees a selection, from 2,052 tokens on. Up to 3K tokens both ways take the same time.

The sums are rounded in another order, so the output is not bit-identical. The likelihood of the next token stays the
same, and the distributions move less than with prompt chunks of 2,048 instead of 4,096 tokens (28K tokens, 1,536
positions each):

| | Loss (NLL) | KL divergence | KL of the other chunk size |
|---|---|---|---|
| English | 1.081 (+0.001 +- 0.004) | 0.010 | 0.013 |
| Code | 0.753 (-0.003 +- 0.003) | 0.006 | 0.009 |
| Korean | 3.188 (-0.002 +- 0.005) | 0.011 | 0.015 |

Numbers hidden in long documents are found as often: 114 of 120 in English at 100K tokens (before 112), 103 of 120 in
Korean at 72K (103), and 33 of 40 at 250K (34).

## Contexts beyond the GPU

Code: `HostTier` in `model/qwen4.py`, `TieredPool` in `engine/prefix_cache.py`. Off by default.

With `--kv-offload`, requests longer than half of the GPU's KV blocks (16K of 32K tokens) keep their keys and
values in pinned host memory, in fp8 (or [NVFP4](#kv-cache-in-4-bits)). Shorter ones stay on the GPU in bf16 as before, and go to the host only when
the GPU's blocks run out.

- **Decode reads the host blocks in place.** It needs 2,048 selected keys per layer, 1 MB over PCIe.
- **Prefill copies a layer's blocks to a staging buffer** on the GPU before its attention, since a chunk's queries
  together select most of the groups. The buffer holds one layer: 0.54 GB at 512K tokens.
- **The indexer's group keys stay on the GPU** (0.37 GB at 512K tokens): every token is scored against all of them.
- **Masks and scores of at most 128 MB each**: longer contexts take fewer tokens at a time.

Measured with documents of this length in which 40 numbers were hidden, asked for one by one:

| | 250K tokens (`--max-model-len 262144`) | 510K tokens (`524288`) |
|---|---|---|
| Time to first token | 110 s | 260 s |
| Asked again (prefix cache) | 0.3 s | 0.6 s |
| Decode | 58 tok/s | 56 tok/s |
| Numbers found | 33 of 40 | 35 of 40 |
| Host memory for KV | 3.7 GB | 7.4 GB |
| Expert slots (7,767 by default) | 7,323 | 7,043 |

Keeping the blocks on the host cost 11% of the time to the first token and 14% of the decode speed at 126K tokens
(fp8 in both places, same output tokens). Since then everything but the copies got faster: 126K tokens take 44 s, and
35 s with the blocks on the GPU in bf16. The misses are mostly numbers of a similarly named object; at 97K tokens
bf16 on the GPU misses some as well (131 of 144 found, fp8 133).

fp8 against bf16, both on the GPU, in Korean (an encyclopedia and novels): 101 and 102 of 120 numbers found in
documents of 72K tokens. The likelihood of the next token is the same within the error at 28K and 64K tokens
(2.863 +- 0.006 and 2.867 at 64K), and the distributions differ about as much as those of bf16 with prompt chunks of
2,048 instead of 4,096 tokens (KL 0.020 and 0.019).

Other requests run in between, see [Long prompts next to other requests](scheduling.md#long-prompts-next-to-other-requests).

## KV cache in 4 bits

Code: `_nvfp4_pack` and `_nvfp4_unpack` in `kernels/attention.py`. Off by default: `--kv-cache-dtype nvfp4`.

Keys and values as vLLM can store them for this model: 4-bit floats (e2m1) with an fp8 scale per 16 values, 4.5 bits
per value. With the indexer's keys, which stay bf16, a block takes 38% of a bf16 block (fp8: 57%). `--kv-offload`
then uses the format on the host too, which takes 4.8 instead of 7.4 GB at 512K tokens (computed from the block size).

Loss and KL divergence against a bf16 KV cache over 20K tokens per language, 2,560 positions each. The first row
shows what rounding alone does: the same model with prompt chunks of 512 instead of 1,024 tokens.

| | English | Code | Korean |
|---|---|---|---|
| bf16, chunks of 512 | -0.003 +- 0.003, KL 0.010 | -0.007 +- 0.003, KL 0.011 | -0.005 +- 0.006, KL 0.028 |
| fp8 | +0.001 +- 0.003, KL 0.010 | -0.003 +- 0.004, KL 0.013 | +0.002 +- 0.007, KL 0.029 |
| NVFP4 | +0.001 +- 0.004, KL 0.016 | -0.001 +- 0.005, KL 0.021 | +0.008 +- 0.008, KL 0.044 |

Of 120 [similar facts](#similar-facts-in-long-documents) in two English documents (about 100K tokens) NVFP4 found 112,
like bf16; of 120 in two Korean ones (72K) 100, bf16 103 (2 fixed, 5 broken).

It is not faster. Unpacking makes prefill attention slower (4,096 tokens at 28K of context: 0.16 s, bf16 0.09 s, fp8
0.10 s), and only bf16 blocks [hold experts](memory.md#kv-memory-as-expert-cache) while they are free.

## Similar facts in long documents

Asked for one of 60 nearly identical notes ("the access code of the red gate is ...") in a long document, the model
sometimes answers with the number of another note, nearly always one that shares the color or the object. Four
documents, two in Korean (72K tokens) and two in English (about 100K), 60 questions each.

It is not the quantization, nor the indexer's selection. Changes against the default (210 of 240 right):

| | Right | Fixed | Broken |
|---|---|---|---|
| Experts in bf16 (the checkpoint's) instead of int4 | 213 of 240 | 11 | 8 |
| All weights in bf16 | 156 of 180 (default: 154) | 8 | 6 |
| Attention to all keys, without the selection | 212 of 240 | 15 | 13 |

How the question is asked does matter:

| | Right | Fixed | Broken | Tokens per answer (median) |
|---|---|---|---|---|
| "Answer with the number only", no reasoning | 209 of 240 | | | 6 |
| "First copy the sentence that states it word for word", no reasoning | 219 of 240 | 16 | 6 | 27-42 |
| `"reasoning_effort": "low"` | 224 of 240 | 22 | 7 | 28-116 |

`high` was no better than `low` (106 and 108 of 120, on the two harder documents). Keep one setting per document: its
text comes first in the prompt, so another setting computes the document again instead of using the prefix cache.
