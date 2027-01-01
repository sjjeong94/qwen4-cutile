# Documentation

How to install and start the server is in the [README](../README.md) of the repository.

| I want to | Read |
|---|---|
| choose the server's options | [settings.md](settings.md) |
| know why it is fast | [optimizations.md](optimizations.md), the overview |
| know how well the model answers | [evaluation.md](evaluation.md) |
| measure a change | [measuring.md](measuring.md) |
| find something to improve | [todo.md](todo.md), and first [dropped-ideas.md](dropped-ideas.md) |
| fine-tune the draft model | [training.md](training.md) |
| work on the GPU code | [runtime.md](runtime.md) |

## The optimizations in detail

| Document | About |
|---|---|
| [memory.md](memory.md) | quantization, the expert cache, and the n-gram rows on the disk |
| [decode.md](decode.md) | CUDA graphs, kernels, the output vocabulary, sampling |
| [speculative-decoding.md](speculative-decoding.md) | MTP, DFlash2, copies of the request's own text, and when drafts pay |
| [prefill.md](prefill.md) | the time to the first token |
| [long-contexts.md](long-contexts.md) | attention over selected keys, contexts beyond the GPU, the KV cache's formats |
| [scheduling.md](scheduling.md) | several requests, and the prefix cache |
| [images.md](images.md) | the vision encoder |

## Where new text goes

- A finding has one place, the document of its area. Others link to it instead of repeating it.
- A change that pays gets a section there and a row in the table of [optimizations.md](optimizations.md#what-was-done).
- One that does not pay gets a row in [dropped-ideas.md](dropped-ideas.md), and leaves [todo.md](todo.md).
- A new option gets a row in [settings.md](settings.md).
