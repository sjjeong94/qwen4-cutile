# Runtime API

Every API the server uses at run time to talk to the GPU: allocate memory, copy, launch kernels, synchronize and
replay graphs. There is no PyTorch and no hand-written C++ or CUDA C: everything goes through three Python packages and
a thin wrapper in this repository.

| Layer | Package | Declared in `pyproject.toml` | Tested with | Used for |
|---|---|---|---|---|
| Wrapper | `qwen4_cutile.runtime` | - | - | one device, one stream, a tensor type, a launch helper |
| Objects | `cuda.core` | `cuda-core[cu13]>=1.3.1` | 1.3.1 | device, streams, events, memory, copies, graphs |
| Kernels | `cuda.tile` (cuTile) | `cuda-tile[tileiras]>=1.8.1` | 1.8.1 | compiling and launching kernels |
| Driver | `cuda.bindings` | comes with `cuda-core` | 13.5.1 | one call: free GPU memory |

The operations inside kernels (`ct.load`, `ct.mma`, ...) are cuTile's kernel language, not runtime calls, and are not
listed here.

- [cuda.core](#cudacore)
- [cuda.tile](#cudatile)
- [cuda.bindings](#cudabindings)
- [The wrapper: qwen4_cutile.runtime](#the-wrapper-qwen4_cutileruntime)
- [How the pieces are used together](#how-the-pieces-are-used-together)
- [File reads](#file-reads)
- [Environment variables](#environment-variables)

## cuda.core

### Device and streams

| API | What it does here | Where |
|---|---|---|
| `Device(0)` | the only GPU used | `runtime/device.py` `init` |
| `Device.set_current()` | makes its context current on the calling thread | `runtime/device.py` `init` |
| `Device.create_stream()` | the compute stream, and a second one for copying experts | `runtime/device.py` `init`, `model/qwen4.py` `ExpertStore.allocate` |
| `Device.memory_resource` | the GPU memory pool (a `DeviceMemoryResource`) | `runtime/device.py` `trim`, `runtime/tensor.py` |
| `Stream.handle` | raw handle for `ct.launch` | `runtime/device.py` `stream_handle` |
| `Stream.sync()` | the host waits for all work on the stream | `runtime/device.py` `sync`, `ExpertStore.close` |
| `Stream.record()` | returns an `Event` that marks this point of the stream | `ExpertStore` |
| `Stream.wait(event)` | the stream waits for the event; the host does not | `ExpertStore` |
| `Stream.create_graph_builder()` | starts a graph capture | `Qwen4Model._capture` |

### Events

| API | What it does here | Where |
|---|---|---|
| `Event.is_done` | asks, without waiting, whether an expert copy has finished | `ExpertStore._apply_done` |
| `Event.sync()` | the host waits for the event | `ExpertStore._apply_done`, `ExpertStore.maintain` |
| `EventOptions(timing_enabled=True)`, `end - start` | kernel times in ms | `bench/profile_decode.py` only |

### Memory and copies

| API | What it does here | Where |
|---|---|---|
| `DeviceMemoryResource.allocate(n, stream=)` | every GPU allocation, in stream order | `DeviceTensor.empty`, `Arena` |
| `DeviceMemoryResource.trim()` | gives unused pool memory back to the driver | `runtime/device.py` `trim` |
| `DeviceMemoryResource.attributes.reserved_mem_current` | what the pool holds, for `--gpu-memory-utilization` | `runtime/device.py` `free_memory` |
| `LegacyPinnedMemoryResource().allocate(n)` | page-locked host memory (`cuMemAllocHost`), which kernels can also read and write over PCIe | `model/qwen4.py` `pinned`, `HostBlocks` |
| `Buffer.handle` | the address, for pointer arithmetic and numpy views | `runtime/tensor.py`, `pinned` |
| `Buffer.from_handle(ptr, n)` | a view of any host or GPU address, so that a part of an allocation can be copied | every copy |
| `Buffer.copy_from(src, stream=)` | host to GPU, and GPU to GPU | `DeviceTensor`, `HostTier.stage`, `_DecodeGraph.feed` |
| `cuda.core.utils.copy_batch(stream, srcs, dsts)` | many copies with one call | `ExpertStore._copy`, `ExpertStore._move`, `HostBlocks.copy` |
| `Buffer.copy_to(dst, stream=)` | GPU to host | `DeviceTensor.numpy`, `ExpertStore.finish_step` |
| `Buffer.fill(0, stream=)` | clears memory | `DeviceTensor.zero_` |
| `Buffer.close()` | frees the pinned experts at once | `ExpertStore.close` |

GPU buffers are not closed explicitly: they return to the pool when Python drops the last reference. The pool never
gives memory back by itself (its release threshold is the maximum), hence `trim()` before free memory is measured.

### Graphs

| API | What it does here |
|---|---|
| `GraphBuilder.begin_building()` | capture starts (mode `relaxed`, the default) |
| `GraphBuilder.stream` | the stream to launch kernels on while capturing |
| `GraphBuilder.end_building()` | capture ends |
| `GraphBuilder.complete()` | returns the launchable `Graph` |
| `Graph.launch(stream)` | runs a decode step: one call instead of about 950 kernel launches |
| `Graph.close()` | frees the least recently used graph beyond `MAX_GRAPHS` (32) |

All in `Qwen4Model._capture` and `_graph_step` (`model/qwen4.py`).

## cuda.tile

| API | What it does here | Where |
|---|---|---|
| `@ct.kernel`, `@ct.kernel(occupancy=n)` | marks a Python function as a kernel; `occupancy` is a compiler hint | `kernels/*.py` |
| `@ct.function` | a function that kernels call | `kernels/*.py` |
| `ct.Constant[int]` (also `bool`) | an argument that is compiled into the kernel: one variant per value | `kernels/*.py` |
| `ct.launch(stream, grid, kernel, args)` | compiles the kernel for these argument types if necessary, and launches it | `runtime/device.py` `launch` only |

- **Compilation happens at the first launch** of each combination of argument types and constants. The results are kept
  in the process and on disk (`~/.cache/cutile-python`), so the engine's warm-up compiles them once and later starts
  load them.
- **Tensors are passed by protocol**: cuTile reads `__cuda_array_interface__` (address, shape, strides, type). bfloat16
  has no numpy type and is passed as `<V2`.
- **Host memory works too**: a kernel argument may be a view of pinned memory. Uncached experts and the KV cache of
  `--kv-offload` are read this way.
- Kernel source must be in a file: functions made with `exec` do not compile.

## cuda.bindings

| API | What it does here | Where |
|---|---|---|
| `driver.cuMemGetInfo()` | free and total GPU memory, to size the expert cache and for `--gpu-memory-utilization` | `runtime/device.py` `free_memory`, `Engine._mem_info` |

## The wrapper: qwen4_cutile.runtime

The rest of the code uses these instead of `cuda.core`, except for the expert copies, pinned memory and graphs above.

### `runtime/device.py`

| Function | What it does |
|---|---|
| `init(device_id=0)` | creates the device and the compute stream once; returns the device |
| `device()`, `stream()` | the device; the current stream (both call `init`) |
| `stream_handle()` | the current stream's handle as an `int` |
| `launch(kernel, grid, *args)` | launches on the current stream; `grid` is an int or a tuple of up to 3 |
| `use_stream(s)` | context manager: launches and copies go to `s` (graph capture) |
| `sync()` | the host waits for the current stream |
| `trim()` | `sync()`, then gives unused pool memory back |
| `free_memory(margin=0, limit=None)` | bytes that the process may still allocate: `margin` stays free for other programs, and the process gets no more than `limit` in all |

### `runtime/tensor.py`

`DeviceTensor` (imported as `DT`) is an address with a shape, strides (in elements) and a type. Views share the buffer
and keep it alive.

| Member | What it does |
|---|---|
| `empty(shape, dtype)`, `zeros(shape, dtype)` | allocate; from the active `Arena`, if there is one |
| `from_numpy(arr, dtype=None, sync=True)` | upload; `sync=False` does not wait for the copy |
| `copy_from_host(arr, sync=True)` | upload into existing memory |
| `numpy(raw=False)` | download and wait; bf16 becomes float32, or stays uint16 bits with `raw=True` |
| `copy_(src)`, `zero_()` | copy on the GPU, clear |
| `view(*shape)`, `as_strided(shape, strides, offset)`, `t[i, a:b]` | views, no copy; slices have step 1 |
| `shape`, `strides`, `dtype`, `ptr`, `ndim`, `numel`, `itemsize`, `nbytes`, `is_contiguous()` | properties |
| `__cuda_array_interface__` | what cuTile reads |

Copies to and from the host, and `view`, need a contiguous tensor.

| `dtype` | numpy type on the host | | `dtype` | numpy type on the host |
|---|---|---|---|---|
| `bf16` | `uint16` (raw bits) | | `i32` | `int32` |
| `f16` | `float16` | | `i64` | `int64` |
| `f32` | `float32` | | `u8` | `uint8` (also fp8 values) |
| | | | `i8` | `int8` (also NVFP4 KV) |

`Arena(nbytes)` hands out parts of one GPU buffer. `with arena:` makes `DeviceTensor.empty` use it, so that the
addresses a graph records stay valid. `mark()` and `reset(mark)` give memory back in stack order; `peak` is the most
that was used.

`Workspace` does the same for a prefill step with GPU memory lent by the expert cache: `DeviceTensor.empty` takes
pieces of it, which return when the tensor is dropped, and what does not fit comes from the pool. Tensors that outlive the
step are made under `Workspace.paused()`.

### `runtime/safetensors_io.py`

| API | What it does |
|---|---|
| `SafetensorsDir(path)` | all tensors of a checkpoint directory, by name |
| `.get(name)` | memory-mapped array, no copy (bf16 as `uint16` bits) |
| `.get_f32(name)` | the same as float32 |
| `.location(name)` | file and byte offset, for direct reads |
| `.shape(name)`, `.dtype(name)`, `.keys()`, `name in d` | metadata |
| `bf16_to_f32(bits)`, `f32_to_bf16(x)` | conversion in numpy, rounding to nearest even |

## How the pieces are used together

**Two streams.** Kernels and most copies run on the compute stream. Experts are copied on a second one, so that
kernels go on meanwhile. Events keep the order without stopping the host:

```python
copy_stream.wait(stream().record())    # kernels that may still read the slots finish first
...                                    # copy_batch(copy_stream, sources, slots)
event = copy_stream.record()
stream().wait(event)                   # prefill: the kernels that need the experts wait for the copy
```

Decode does not wait either way: it reads a missing expert from pinned memory, and asks `event.is_done` before the
next step whether a copy has arrived. The host waits only at the start of a prefill step, for copies that earlier
decode steps started.

**Graphs** record addresses, not values. Each one therefore has its own input buffers, filled by copies before
`Graph.launch`, and its temporaries come from an arena:

```python
gb = stream().create_graph_builder()
gb.begin_building()
with use_stream(gb.stream), arena:
    ...                                # the decode step, launched as usual
gb.end_building()
graph = gb.complete()
graph.launch(stream())                 # every later step of the same shape
```

**Host synchronization.** Within a step the host waits only for results it needs: the sampled tokens, and during
prefill the expert choices of each layer. Loading, graph capture and the warm-up also call `sync()`.

## File reads

Weights are read without a GPU API (no GPUDirect Storage):

| API | Used for |
|---|---|
| `numpy.memmap` | dense weights of the checkpoint |
| `readinto` into pinned memory, `os.posix_fadvise(DONTNEED)` | the int4 experts, without filling the page cache |
| `os.preadv`, `os.posix_fadvise(RANDOM, WILLNEED)` | rows of the n-gram tables, during every step |

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `SERVE_QWEN4_GRAPHS` | `1` | `0`: launch every kernel from Python instead of using graphs |
| `SERVE_QWEN4_GRAPH_ARENA_MB` | `64` | size of the arena for graphs |
| `SERVE_QWEN4_RESERVE_GB` | `3` | GPU memory left free by the expert cache when `Qwen4Model` is used without the engine |
| `SERVE_GPU_MARGIN_GB` | `0.3` | GPU memory left free for other programs, if `--gpu-memory-utilization` does not leave more |
| `CUDA_TILE_CACHE_DIR` | `~/.cache/cutile-python` | where cuTile keeps compiled kernels; `off` disables it |
