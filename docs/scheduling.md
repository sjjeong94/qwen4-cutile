# Scheduling and prefix caching

How requests share the GPU, and what one can reuse of another's work. Code: `engine/engine.py`, `engine/prefix_cache.py`. Part of
the [optimizations](optimizations.md). How to read the numbers: [measuring.md](measuring.md).

## Requests next to each other

### Continuous batching

All requests that decode share a step, prefill chunks of any requests share one, and new requests join between steps.

The KV cache is paged in blocks of 64 tokens and shared by all requests. When it runs out, the KV of cached
prefixes goes to [host memory](#kv-in-host-memory) first. Then the youngest request is preempted; later it goes on from
its last whole block.

### Decode steps during a prefill step

Code: `_step`, `_decode_between` and `_blocks_for_between` in `engine/engine.py`, `between` in `Qwen4Model.step`,
`settle` in `ExpertStore`.

A step is one pass over all layers. While one computed a chunk of 4,096 tokens, all other requests waited: 1.1 s, and 2 s
and more in long contexts. Now they have steps of their own, one before the chunk and then one about every 80 ms
(`PAUSE`) between two of its layers.

- **The host launches prefill layer by layer** anyway, as it reads each layer's routing. A decode step is another
  CUDA graph on the same stream, so nothing has to be saved or restored.
- **The expert cache** stays in use by both. Between two layers the table is that of the layer before, whose experts are
  in place. An expert that was copied ahead for a later layer is not in the table yet; if a decode step needs it too, its
  GEMMs store it a second time, and the layer gives one of the two slots back. Decode copies nothing else in the
  meantime: the prompt's copies need PCIe.
- **KV blocks** cannot be taken back from the expert cache in the middle of a prefill step. So the decoding requests get
  blocks for their next tokens before it starts (640 tokens, all requests together). One that uses them up waits for the
  next step.
- **Their time counts**: after a chunk of a [long prompt](#long-prompts-next-to-other-requests) the others get less time
  for themselves, by as much as they had during the chunk.

| Two streams beside a prompt | Before | Now |
|---|---|---|
| Longest pause, prompt of 4,000 tokens | 1.10 s | 0.13 s |
| Longest pause, 16,000 tokens | 1.09 s | 0.16 s |
| Both streams together during the 16,000 tokens | 62 tok/s | 69 tok/s |
| First token of the 16,000 tokens | 6.6 s | 6.2 s |

The two columns were measured on different days, the second with 700 more expert slots, which is a part of the last two rows'
gain. When only a part of these steps' time counted, the prompt took 7.7 s.

**The same output as alone.** In a shared step, decoded tokens went through the prefill kernels, which round
differently, and 6 of 10 simultaneous requests of 60 to 100 tokens gave another answer than one by one, also at
temperature 0. Now they always take the decode kernels, and all 10 give the same answers as one by one. Two cases still
round differently:

- Next to a request with more than 2,051 tokens of context, all tokens of a decode step take the kernel that reads
  [selected keys only](long-contexts.md#attention-over-selected-keys).
- A prompt with at most 16 tokens left to compute takes the decode kernels, but not if it shares its step with another
  prompt.

`--decode-prefill-tokens` still limits how much prefill a step may contain while others decode.

### Long prompts next to other requests

A prompt of several steps used to take the whole token budget of each step until it was done, and requests that
came later waited for it: 9 minutes in the worst case with a 480K prompt. Admitting them alone would not have
helped, as a step with a chunk of 4,096 of its tokens takes about 5 s and gives every other request one token. Now
(`_schedule` in `engine/engine.py`):

- **Time is shared.** After a step with a chunk of a long prompt, steps without one follow for as long as it took, if
  there is anything else to compute (`--long-prompt-share`, default 0.5). Alone, a long prompt runs as before.
- **Several long prompts take turns**: the oldest one, and the one with the least left to compute.
- **Requests start only if the running prompts keep the KV blocks they will need**, and never displace an older
  request. A long prompt that finds no slot or blocks because of younger requests is let in before more of those.

Requests that arrive during a long prompt, streamed (150 tokens each):

| | Before | Now |
|---|---|---|
| One short request during a 97K prompt: first token | 45 s | 1.7 s |
| - its last token | 47.5 s | 5.4 s |
| Six short requests 4 minutes into a 480K prompt: last token | 311 s | 4.6 s |
| 23K prompt 5 minutes into a 480K prompt: first token | not measured (over 4 minutes) | 37 s |
| The 97K prompt itself, with 7 short requests (before: 1) | 55 s | 56 s |
| The 480K prompt itself, with the requests above and 3 more | 548 s (12 short requests) | 573 s |

The cost: a request that decodes for a long time takes half of the time from a long prompt, which can then take up to
twice as long.

### Clients that go away

Code: `Reader` and `_while_connected` in `server/http.py`.

When a client closes its connection, because of a timeout or because the user stops the answer, its request ends within
a step. This used to be so only for streams. Other requests ran to their end, which without `max_tokens` can be the rest
of the context. A client that closes only its sending side counts as gone too.

## Prefix caching

KV blocks can be shared between requests, but a DeltaNet layer's state summarizes the whole prefix and
cannot be cut into blocks. A cache entry is therefore a set of shared KV blocks **plus** a snapshot of
all recurrent states at that position, kept in pinned host memory (33 MB). The prefill step writes the snapshot in the
middle of its chunk, so no extra step is needed. Each request leaves one at the last whole block of its prompt, which
the next turn of the conversation reuses.

### Answers

Code: `_copy_states` and `_keep_answer` in `engine/engine.py`. Off with `--no-answer-cache`.

The next turn also repeats the answer, which prefill used to compute again. Now the state that decoding left at the
answer's last whole block becomes an entry as well.

- Whenever a request's output passes the end of a block, its state is copied to a free state slot (0.1 ms). When the
  answer is done, the last copy goes to the cache (2.6 ms). A verify step may pass the end with later drafts, then the
  accepted tokens up to there are [replayed](memory.md#memory-that-is-only-sometimes-used) into the copy.
- Together that costs 0.2% of the decode speed. With 8 requests that all verify drafts no slot is free, and their
  answers are computed again as before.
- The entry is of use only if the client sends the answer back as it was, and it splits into the same tokens. One of
  four answers with 1,200 tokens did not (a Korean one).

| First token of the next turn | Without | With |
|---|---|---|
| After 300 tokens | 140 ms | 59 ms |
| After 1,200 tokens | 290 ms | 86 ms |

**The next answer can differ from one without the entry**, also at temperature 0. The kept state has the same bits as
decoding without drafts, but prefill computes the same tokens with other kernels and int8 activations, and rounding
flips some expert choices. That is not worse, only different: over the last tokens of 5 answers the KL divergence between
the two is 0.17, and the other ways to compute the same text (prefill in one or two chunks, with int8 or bf16
activations, all of it by decoding) differ from each other by 0.07 to 0.27.

### Shared system prompts

The entry at the end of a prompt often ends inside the user's message, so another conversation with the same system prompt
could not use it. Prefill now also stops at the first user turn and takes a snapshot there, covering the
system prompt and tools.

- System prompts under 256 tokens (`MIN_SHARED_TOKENS`) are skipped.
- Requests that arrive while another one is computing the same system prompt wait for its entry (`_pending`).
  Unrelated requests are not held back.
- Every use marks the entry as recent, so a long conversation does not evict it.

| Time to first token, 190-300 token questions | Without | First request | Later requests |
|---|---|---|---|
| 2,000-token system prompt | 1.45-1.49 s | 1.91 s | 0.47 s |
| 6,000-token system prompt | 3.6-4.1 s | 3.77 s | 0.43 s |
| 2,000 tokens, last of 8 simultaneous requests | 9.0 s | - | 2.65 s |

The first request pays for one more prefill step. Requests that hit the entry of a prompt or a system prompt produced
the same greedy tokens as cold ones ([not so](#answers) with an answer's). Compared with the feature switched off, greedy
output can differ, because chunk boundaries round the DeltaNet state (5 of 9 prompts did).

### Long documents

Code: `_snap_points` in `engine/engine.py`, `parting` in `engine/prefix_cache.py`.

Another question about the same document is a new conversation. The entries at the end of the first one's prompt and
answer are of no use to it, as they go on beyond the document. So there are two more kinds:

- **Every 4,032 tokens of a prompt** (63 blocks). A step ends at each snapshot, and next to requests that decode it has a
  few tokens less than 4,096. Snapshots every 4,096 tokens would need one more step of a few tokens each.
- **Where two prompts part.** The second question computes the rest of the document from the last of those snapshots on,
  and leaves one at the end of what it has in common with the first. From the third question on, only the question is
  left to compute. Where this entry lies depends on the questions before, so an answer [can differ](#answers) from one
  without it, as with the entries of answers. `--no-answer-cache` leaves out both.

Requests that arrive while the same document is computed wait for its entries, as with system prompts. So the prompt of
an API call with `n` > 1 is computed once.

| Time to first token | Before | Now |
|---|---|---|
| Documents of 9,000 to 20,000 tokens, first question | 4.09 s | 3.9 s |
| - second question | 4.11 s | 0.87 s |
| - third question | 4.09 s | 0.32 s |
| Three documents of 9,000 tokens in turns, later questions | 2.71 s | 0.41 s |
| Four requests at once with the same prompt of 800 tokens, the last one | 0.82 s | 0.60 s |

### Which entry goes

Code: `evict_one`, `_likely` and `learn` in `engine/prefix_cache.py`.

There are 16 snapshots (`--prefix-cache-slots`). When all are taken, the entry with the least worth goes: the tokens to
compute again without it, counted from the next shorter entry of the same text, times how likely it is to be used.

| Entry | Likely |
|---|---|
| Last one of a conversation, end of a system prompt, where the prompts of two requests part | 1 |
| Last one inside a long prompt, for another question about the document | 0.5 |
| End of a prompt, next to the end of its answer | 0.05 |
| One that another request has gone on from | 0.02 |

- **Age counts too.** The worth is counted from a clock that rises to the worth of each likely entry that goes. So the
  entry of a long document outlives many short questions, but not for ever.
- **Clients that change the answer**, for example by leaving out the thoughts, start their next turn from the end of the
  prompt. The cache notices this and keeps those entries instead.

| Prompt tokens to compute, mean (simulated) | 8 snapshots, 512 blocks, rule before | Now |
|---|---|---|
| 16 chats in turns, 240 new tokens each time | 833 | 129 |
| 12 chats of 9,000 tokens in turns | 9,512 | 307 |
| 2 agents, tool results of 200 to 2,500 tokens | 4,476 | 1,369 |
| 9 documents of 9,000 tokens asked about in turns | 9,047 | 386 |
| 10 chats and 5 documents of 5,000 to 20,000 tokens, some more often than others | 4,385 | 875 |

With more conversations in turn than snapshots each one computes its whole prompt again (18 chats: 833).

### KV in host memory

Code: `HostBlocks` and `free_blocks` in `engine/prefix_cache.py`, `_move_idle_blocks` and `_preempt` in
`engine/engine.py`.

When the KV blocks ran out, the least recently used entry was lost, and a preempted request computed its prompt and output
again. Now their KV goes to pinned host memory, bit for bit, and comes back when a request starts from the entry
(18,000 tokens: 0.5 GB, 45 ms).

- **Up to 4 GB** (`--prefix-cache-ram`), 153,000 tokens. The memory is taken in pieces of 256 MB when it is needed, and
  only as long as 3 GB stay available to other programs.
- **Before the blocks run out**: KV that only the cache holds takes slots from the [expert cache](memory.md#expert-cache). With more than
  512 such blocks on the GPU, the least recently used ones go, at most 32 per step (4 ms).
- **Each block once.** Copies are found by the tokens up to their end, so entries that begin with the same text share
  them, and the next turn of a chat copies only what is new.

| Two chats of 18,000 tokens in turns, 300 new tokens each time | Before | With the snapshots above | And with more blocks and host memory |
|---|---|---|---|
| First token of the later turns | 5.13 s | 2.02 s | 0.36 s |
