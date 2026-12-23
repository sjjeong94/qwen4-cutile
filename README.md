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

The first start quantizes the experts into `~/.cache/serve/` (17.1 GB, ~3 min). Later starts take
~15 s. The host needs ~18 GB of free RAM.

```bash
curl localhost:8000/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
uv run python scripts/chat_cli.py                # interactive terminal client
```

Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`. Run
`uv run qwen4-cutile --help` for the server options.

Supported: text input, streaming, tool calls, reasoning, logprobs, MTP speculative decoding,
prefix caching, 32K context. Not supported: images.

## Performance (RTX 5060 Ti 16 GB)

- Single-stream decode: ~115 tok/s with MTP, ~73 without
- Second turn over a 30K-token document: 0.22 s to first token, because of prefix caching

How it gets there, the settings that trade quality or latency for speed, and what did not work:
[docs/optimizations.md](docs/optimizations.md).

## Tests

```bash
uv run python -m unittest tests.test_parsing tests.test_row_reader tests.test_ngram_ahead tests.test_shared_prefix tests.test_expert_admission tests.test_expert_prefetch tests.test_draft_head tests.kernels.test_qwen4_kernels tests.kernels.test_indexer tests.kernels.test_sampling
uv run python -m unittest tests.test_qwen4_model     # GPU model vs numpy reference (~5 min)
```

## License

MIT. See [LICENSE](LICENSE).
