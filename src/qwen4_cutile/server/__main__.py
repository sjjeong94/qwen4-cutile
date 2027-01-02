"""OpenAI-compatible Qwen4 server.

    uv run qwen4-cutile --model models/Qwen4-35B-A3B --port 8000
"""

import argparse
import asyncio
import logging
from pathlib import Path

from qwen4_cutile.chat_template import ChatTemplate
from qwen4_cutile.engine.engine import Engine, EngineConfig
from qwen4_cutile.engine.output_vocab import OUTPUT_VOCABS
from qwen4_cutile.model.registry import tokenizer_dir
from qwen4_cutile.server import logs
from qwen4_cutile.server.http import HTTPServer
from qwen4_cutile.server.openai_api import OpenAIAPI, generation_defaults


async def serve(server: HTTPServer, engine: Engine, host: str, port: int):
    """Until Ctrl+C. The engine stops before the event loop, to which it delivers the output of requests in progress."""
    try:
        await server.serve(host, port)
    finally:
        engine.shutdown()


def main(argv=None):
    p = argparse.ArgumentParser(prog="qwen4-cutile", description="OpenAI-compatible Qwen4 server (cuTile kernels)")
    p.add_argument("--model", default="models/Qwen4-35B-A3B", help="model directory")
    p.add_argument("--served-model-name", default=None, help="model id reported by the API (default: dir name)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-num-seqs", type=int, default=16, help="max concurrent sequences")
    p.add_argument("--max-num-batched-tokens", type=int, default=4096,
                   help="token budget per step (prefill chunk size; smaller: new requests wait less for the step of a long "
                        "prompt, which gets slower)")
    p.add_argument("--decode-prefill-tokens", type=int, default=0,
                   help="prefill tokens per step while some request decodes (0: no cap)")
    p.add_argument("--long-prompt-share", type=float, default=0.5,
                   help="share of the time that prompts longer than a step get while there are other requests "
                        "(1: a chunk of them in every step)")
    p.add_argument("--max-model-len", type=int, default=32768, help="max prompt + completion tokens")
    p.add_argument("--num-kv-blocks", type=int, default=None,
                   help="KV cache blocks of 64 tokens for all requests and the prefix cache together (default: 2048, or up "
                        "to 30%% of a smaller expert cache, but enough for one context). Blocks that nobody uses hold experts")
    p.add_argument("--kv-offload", action="store_true",
                   help="keep the KV cache of long requests in host memory (fp8, or nvfp4 with --kv-cache-dtype nvfp4), for a --max-model-len that does not fit "
                        "on the GPU: 0.9 GB of RAM per 64K tokens")
    p.add_argument("--gpu-memory-utilization", type=float, default=None,
                   help="share of the GPU's memory that the server uses at most, such as 0.5 (default: all that is free); "
                        "with less memory fewer experts are on the GPU: slower, but the same output")
    p.add_argument("--prefix-cache-slots", type=int, default=16,
                   help="DeltaNet state snapshots kept for prefix caching, ~33 MB of RAM each with a bf16 state (0 disables). A "
                        "long document or a conversation takes 1 to 3 of them")
    p.add_argument("--prefix-cache-ram", type=float, default=4.0, metavar="GB",
                   help="RAM at most for the KV of conversations and documents in the prefix cache that make room on the GPU, "
                        "0.5 GB per 19,000 tokens; taken as it is needed (0: they are dropped)")
    p.add_argument("--no-answer-cache", action="store_true",
                   help="compute an answer again as part of the next turn's prompt, instead of going on from the state after it: "
                        "slower, but the next answer does not depend on what is in the cache")
    p.add_argument("--no-vision", action="store_true", help="take no images: 0.9 GB less RAM")
    p.add_argument("--max-image-tokens", type=int, default=4096,
                   help="tokens of an image at most, one for 32 x 32 pixels; larger images are scaled down (default: 4096, such as "
                        "2048 x 2048 pixels, which take 1.2 s to encode)")
    p.add_argument("--no-speculative", action="store_true", help="disable speculative decoding")
    p.add_argument("--draft", choices=["mtp", "dflash2"], default="mtp",
                   help="what drafts tokens for speculative decoding: the checkpoint's MTP layer, or the DFlash2 draft model "
                        "(scripts/download_model.py qwen4-35b-a3b-dflash2), which is meant for one request at a time")
    p.add_argument("--draft-model", default=None, metavar="DIR", help="directory of the DFlash2 model (default: --model + -Dflash2)")
    p.add_argument("--spec-max-batch", type=int, default=16,
                   help="speculate only while at most this many requests are running (the model may set a lower limit: "
                        "8 for Qwen4)")
    p.add_argument("--num-spec-tokens", type=int, choices=(1, 2, 3), default=3,
                   help="MTP drafts per request and step at most; fewer when the MTP is unsure of them, or with more than 2 "
                        "requests")
    p.add_argument("--spec2-max-batch", type=int, default=8,
                   help="use more than 1 draft only while at most this many requests are running")
    p.add_argument("--no-prompt-lookup", action="store_true",
                   help="do not draft tokens by copying from the request's own text")
    p.add_argument("--hl-tables", default=None, metavar="FILE",
                   help="draft with hl-drafter too while one request runs, with this table file: 5 to 9%% faster (needs its Python "
                        "package, see docs/speculative-decoding.md)")
    p.add_argument("--weight-dtype", choices=["w8a8", "int8", "bf16"], default="w8a8",
                   help="linear layers (int8: weights with a scale per output row and 128 inputs, half the memory; "
                        "w8a8: also int8 activations in prefill and for some of decode, which makes it faster)")
    p.add_argument("--kv-cache-dtype", choices=["bf16", "fp8", "nvfp4"], default="bf16",
                   help="full-attention KV cache storage (fp8: e4m3, 1.8 times the tokens; nvfp4: 4 bits, 2.6 times)")
    p.add_argument("--gdn-state-dtype", choices=["bf16", "f32"], default="bf16",
                   help="storage of the DeltaNet recurrent state (f32: exact as computed, twice the memory)")
    p.add_argument("--ngram-dtype", choices=["int4", "bf16"], default="int4",
                   help="n-gram table: a 4-bit copy, read faster from the disk (11.5 GB there, made at the first start), or bf16, "
                        "the checkpoint's")
    p.add_argument("--draft-head", choices=["auto", "subset", "int4", "int8", "model"], default="auto",
                   help="LM head for MTP drafts: the rows of 64K common tokens (auto; drafts are verified, so the output "
                        "stays the same), a 4-bit copy of all rows, an int8 copy (bf16 weights only) or the "
                        "model's own")
    p.add_argument("--output-vocab", choices=OUTPUT_VOCABS, default="ko-en",
                   help="tokens the model may put out. ko-en (default): only Korean, English, code and symbols; the LM head has no rows "
                        "for the rest, so there is no Chinese in the output. Prompts may be in any language")
    p.add_argument("--generation-config", choices=["auto", "none"], default="auto",
                   help="auto: requests that leave out temperature / top_p / top_k get the model's recommended "
                        "values from generation_config.json; none: OpenAI's defaults (1.0, 1.0, no top-k)")
    p.add_argument("--log-level", default="info",
                   help="debug: also successful completions as HTTP requests, health checks and decode graph captures")
    args = p.parse_args(argv)

    logs.setup(args.log_level)
    log = logging.getLogger("qwen4_cutile")

    engine = Engine(EngineConfig(
        model_dir=args.model, max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens, max_model_len=args.max_model_len,
        decode_prefill_tokens=args.decode_prefill_tokens, long_prompt_share=args.long_prompt_share,
        num_kv_blocks=args.num_kv_blocks, kv_offload=args.kv_offload, gpu_memory_utilization=args.gpu_memory_utilization,
        prefix_cache_slots=args.prefix_cache_slots, prefix_cache_ram=args.prefix_cache_ram,
        cache_answers=not args.no_answer_cache, vision=not args.no_vision, max_image_tokens=args.max_image_tokens,
        speculative=not args.no_speculative, draft=args.draft, draft_model_dir=args.draft_model, prompt_lookup=not args.no_prompt_lookup,
        hl_tables=args.hl_tables,
        spec_max_batch=args.spec_max_batch, num_spec_tokens=args.num_spec_tokens,
        spec2_max_batch=args.spec2_max_batch, draft_head=args.draft_head, output_vocab=args.output_vocab,
        gdn_state_dtype=args.gdn_state_dtype, kv_cache_dtype=args.kv_cache_dtype,
        weight_dtype=args.weight_dtype, ngram_dtype=args.ngram_dtype))
    engine.start()
    name = args.served_model_name or Path(args.model).resolve().name
    defaults = generation_defaults(args.model) if args.generation_config == "auto" else {}
    if defaults:
        log.info("default sampling: %s (generation_config.json)",
                 ", ".join(f"{k}={v}" for k, v in defaults.items()))
    api = OpenAIAPI(engine, name, ChatTemplate.from_file(tokenizer_dir(args.model)), sampling_defaults=defaults)
    log.info("ready: %s on http://%s:%d/v1", name, args.host, args.port)
    try:
        asyncio.run(serve(HTTPServer(api.routes()), engine, args.host, args.port))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
