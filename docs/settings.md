# Settings

The defaults favor quality and one to a few requests. `uv run qwen4-cutile --help` lists all options, and
[runtime.md](runtime.md#environment-variables) the environment variables for development.

## Long prompts and contexts

| Setting | Use it when | Cost |
|---|---|---|
| `--max-model-len 131072` | prompts of up to 128K tokens | 35 s to the first token at 126K tokens; about 120 fewer expert slots, and those that a long prompt's KV takes |
| `--kv-offload --max-model-len 524288` | prompts of up to 512K tokens | 7.4 GB more RAM (25 GB in all), 4.3 minutes to the first token at 510K tokens; [details](long-contexts.md#contexts-beyond-the-gpu) |
| `--kv-cache-dtype fp8` | the KV cache is full most of the time | quality [close to bf16](long-contexts.md#contexts-beyond-the-gpu) in English, Korean and code; unused KV memory does not [hold experts](memory.md#kv-memory-as-expert-cache) |
| `--kv-cache-dtype nvfp4` | as fp8, or `--kv-offload` with little RAM | [slightly worse in Korean](long-contexts.md#kv-cache-in-4-bits), slower prefill of long prompts |

## Several requests and conversations

| Setting | Use it when | Cost |
|---|---|---|
| `--max-num-seqs 4` | few simultaneous requests: 160 more expert slots | requests beyond 4 wait |
| `--long-prompt-share 0.8` | long prompts matter more than the requests next to them (0.2: the other way round) | those get a fifth of the time while a long prompt is computed |
| `--decode-prefill-tokens 1024` | new requests should wait less for a prompt's step while others decode | slower prefill for those prompts |
| `--max-num-batched-tokens 2048` | new requests should always wait less for a prompt's step | slower prefill of long prompts |
| `--prefix-cache-slots 32` | more than 16 conversations, documents or system prompts in turn | 33 MB of RAM each |
| `--prefix-cache-ram 8` | long ones among them: their KV [waits in RAM](scheduling.md#kv-in-host-memory) (0: none, and it is computed again) | RAM, as it is needed |
| `--no-answer-cache` | the same conversation has to give the same answer at temperature 0, whether it is cached or not | slower [first token](scheduling.md#answers) of the next turn |

## Drafts and output

| Setting | Use it when | Cost |
|---|---|---|
| `--draft dflash2` | 1 or 2 requests at a time, most of all code and math | needs [another model](speculative-decoding.md#dflash2) (0.79 GB); slower than the MTP in Korean, unless [fine-tuned](training.md#results) |
| `--draft-head model` | the output is mostly in a script the draft head lacks | slower for the others |
| `--output-vocab all` | the output may be in [other languages](decode.md#output-vocabulary) than Korean and English | 237 MB more for the LM head; Chinese may slip into Korean answers |

## Memory, images and quantization

| Setting | Use it when | Cost |
|---|---|---|
| `--gpu-memory-utilization 0.5` | other programs need GPU memory: the server uses at most this share of it | the same output, [slower](memory.md#less-gpu-memory): 1 request 77 instead of 135 tok/s |
| `--no-vision` | there are never images | they are refused; 0.9 GB less RAM |
| `--max-image-tokens 1024` | images should take less time and context | details smaller than about 1 megapixel shows are lost |
| `--ngram-dtype bf16` | quality matters more than the first token of new prompts, or 11.5 GB of disk are missing | rows that are not in the page cache take [longer](memory.md#n-gram-table-in-int4): 0.24 s more for 2,048 tokens |
| `SERVE_QWEN4_DENSE_INT4=gdn,attn,shared,head` | throughput with many requests matters most | [quality](memory.md#dense-weights-in-int4) |

`--weight-dtype w8a8` is the default. `int8` keeps [bf16 activations](prefill.md#int8-activations) in prefill.
