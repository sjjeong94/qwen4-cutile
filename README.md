# qwen4-cutile

An OpenAI-compatible server for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on a single
16 GB GPU. Every GPU op is a cuTile kernel; no torch or transformers.

Dense weights (int8) and a cache of int4 experts live on the GPU. The rest of the experts sit in
pinned host memory, and the embedding tables are read from the checkpoint on the host.

## Quick start

```bash
uv sync
uv run python scripts/download_model.py          # -> models/Qwen4-35B-A3B (113.6 GB)
uv run qwen4-cutile --model models/Qwen4-35B-A3B --port 8000
```

The first start quantizes the experts (17.1 GB, ~3 min) and the n-gram table (11.5 GB, ~3 min) into `~/.cache/serve/` and
compiles the kernels (~1.5 min). Later starts take
~20 s. The host needs ~19 GB of free RAM (0.9 of them for the vision encoder: `--no-vision`), and up to 4 GB more for long
conversations and documents in the prefix cache (`--prefix-cache-ram`).

```bash
curl localhost:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
uv run python scripts/chat_cli.py                # interactive terminal client
```

Images go into a message as base64 data URIs (PNG, JPEG, WebP, or the first frame of a GIF); the server does not fetch URLs:

```bash
uv run python scripts/chat_cli.py --prompt "What is in this picture?" --image photo.jpg
(echo '{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,'
 base64 -w0 photo.jpg; echo '"}}, {"type": "text", "text": "What is in this picture?"}]}]}') | tr -d '\n' |
    curl localhost:8000/v1/chat/completions -d @-
```

An image takes a token of the context per 32 x 32 pixels, at most 4,096 of them: larger ones are scaled down
([details](docs/images.md)).

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`. Run
`uv run qwen4-cutile --help` for the server options.

The server puts out only Korean, English, code and symbols: the LM head has no rows for other languages, so the model cannot
answer in Chinese or slip into it. Prompts may be in any language. `--output-vocab all` allows every language
([details](docs/decode.md#output-vocabulary)).

Supported: text and image input, streaming, tool calls, reasoning, logprobs, speculative decoding (MTP or, with `--draft dflash2`, [a draft model](docs/speculative-decoding.md#dflash2), and copies from
the prompt), prefix caching, 32K context by default (tested up to 128K with
`--max-model-len 131072`, and up to 512K with `--kv-offload` as well, see
[Contexts beyond the GPU](docs/long-contexts.md#contexts-beyond-the-gpu)). Not supported: video and audio.

## Performance (RTX 5060 Ti 16 GB)

- Decode, one request: ~130 tok/s, and 250 to 430 when it edits or corrects a text from the prompt
- Decode, several requests: ~190 tok/s with 2, ~300 with 8
- Time to first token: 0.3 s for 1,000 tokens, 1.7 s for 8,000
- Next turn of a chat: 0.06 to 0.1 s to first token, 0.22 s over a 30K-token document, because of prefix caching
- Another question about a document of 9,000 to 20,000 tokens: 0.9 s, and 0.3 s from the third one on (the first: 4 s)
- Answers go on while the prompt of another request is computed, with pauses of up to 0.2 s
- Images: 0.3 to 0.5 s to the first token for 640 x 448 pixels, 2.0 s for 12 megapixels (scaled down to 4)
- With at most 8 GB of the GPU's memory (`--gpu-memory-utilization 0.5`): the same output, ~77 tok/s for one request,
  and 0.9 s to the first token for 1,000 tokens

How it gets there: [docs/optimizations.md](docs/optimizations.md). The settings that trade quality or latency for speed:
[docs/settings.md](docs/settings.md). All documents: [docs/](docs/README.md).

## Tests

```bash
uv run python -m unittest tests.test_parsing tests.test_http tests.test_row_reader tests.test_ngram_ahead tests.test_ngram_table tests.test_shared_prefix tests.test_long_prompts tests.test_expert_admission tests.test_expert_prefetch tests.test_lending_pool tests.test_host_blocks tests.test_memory_limit tests.test_tiered_pool tests.test_expert_scales tests.test_draft_head tests.test_output_vocab tests.test_drafts tests.test_prompt_lookup tests.test_hl tests.test_decode_graphs tests.test_mrope tests.test_image_requests tests.test_image_api tests.test_bench tests.test_eval tests.test_coding tests.test_workspace tests.kernels.test_gdn_replay tests.kernels.test_qwen4_kernels tests.kernels.test_indexer tests.kernels.test_sampling tests.kernels.test_host_tier tests.kernels.test_batch tests.kernels.test_vision tests.kernels.test_dflash2 tests.training.test_data tests.training.test_model
uv run python -m unittest tests.test_qwen4_vision    # vision encoder vs HF transformers (~10 s, needs bench/qwen4_vision_golden.py)
uv run python -m unittest tests.test_qwen4_model     # GPU model vs numpy reference (~5 min)
uv run python -m unittest tests.test_qwen4_images    # questions about images, on the whole engine (~1 min)
# same output wherever the KV blocks are (~1 min each; one after the other, as an engine takes most of the GPU)
uv run python -m unittest tests.test_kv_offload.KvOffloadTest
uv run python -m unittest tests.test_kv_offload.KvOffloadNvfp4Test
# with half of the GPU's memory: stays within it, and the output does not depend on what the memory holds, on where
# KV has been, and on what runs at the same time (~4 min)
uv run python -m unittest tests.test_small_cache
```

## Benchmarks

One model load each, so stop the server first.

```bash
systemd-run --user --scope -p MemoryMax=26G uv run python bench/run.py --check         # ~1.5 min
systemd-run --user --scope -p MemoryMax=26G uv run python bench/serving.py --check     # ~2.5 min
systemd-run --user --scope -p MemoryMax=26G uv run python bench/profile_decode.py      # time per kernel
```

`bench/run.py` measures time to first token and decode speed on fixed prompts and compares them, and the
output tokens, with `bench/baseline.json` ([what to check first](docs/measuring.md#before-measuring)). `bench/serving.py` does the same for what the prefix cache and the scheduler
are for: questions about documents, long chats in turns, and streams while a prompt is computed
(`bench/baseline_serving.json`). `--check` fails if a speed is more than
10% lower or tokens changed.
Runs of the same code have differed by up to 8%, so repeat a run that fails narrowly. After a change that is
meant to be faster, update the baseline with `--save-baseline`.

`bench/eval.py` measures how often the model answers right, through a running server: GPQA Diamond, KMMLU, KMMLU-Pro (which
needs a Hugging Face login), MMMU-Pro (questions about pictures; run it with `uv run --with pyarrow`), and the newest problems of LiveCodeBench, whose programs run without access to files or the network. `--compare` sets two runs side by side, such as with other server settings. Results: [docs/evaluation.md](docs/evaluation.md).

```bash
uv run qwen4-cutile --max-model-len 65536
uv run python bench/eval.py gpqa --limit 20              # 10 minutes; without --limit all 198 questions
```

`bench/drafts.py` shows where the DFlash2 draft model fails and how many tokens per step it gives (~2 min),
`bench/draft_speed.py` how fast decoding is with different draft models (~10 min) or with the MTP (~15 min).
[docs/training.md](docs/training.md) is about fine-tuning it.

## License

MIT. See [LICENSE](LICENSE).
