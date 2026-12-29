"""Where a one-token decode step goes: step time against expert misses, then GPU time per kernel. Half a minute.

    systemd-run --user --scope -p MemoryMax=26G uv run python bench/profile_decode.py [--steps 300]

The first part replays the captured graph, as the server does. The second launches the kernels one by one
with a CUDA event around each, which adds about 1 us per launch (1 ms per step). GB/s: weight bytes over
time, for the int8 GEMMs; compare with the GPU's memory bandwidth.
"""

import argparse
import importlib
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KERNEL_MODULES = ("attention", "elementwise", "gdn", "gemm", "indexer", "norm", "qwen4")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(ROOT / "models" / "Qwen4-35B-A3B"))
    p.add_argument("--prompt", default="Explain how a GPU executes a matrix multiplication, in detail.")
    p.add_argument("--steps", type=int, default=300)
    a = p.parse_args()

    from cuda.core import EventOptions
    from tokenizers import Tokenizer

    from qwen4_cutile.chat_template import ChatTemplate
    from qwen4_cutile.model.batch import ForwardBatch, SeqInput
    from qwen4_cutile.model.qwen4 import Qwen4Cache, Qwen4Model
    from qwen4_cutile.model.registry import tokenizer_dir
    from qwen4_cutile.runtime import device as dev

    td = tokenizer_dir(a.model)
    ids = Tokenizer.from_file(str(td / "tokenizer.json")).encode(ChatTemplate.from_file(td).render(
        [{"role": "user", "content": a.prompt}], reasoning_effort="off"), add_special_tokens=False).ids
    eager_steps, skip = 25, 5
    blocks = list(range(-(-(len(ids) + a.steps + eager_steps + 1) // 64)))
    model = Qwen4Model(a.model, weight_dtype="w8a8", reserve_bytes=3 * 2**30)      # (as the server)
    cache, store = Qwen4Cache(model.cfg, 1, len(blocks)), model.experts
    pos = 0

    def step(tokens):
        nonlocal pos
        batch = ForwardBatch([SeqInput(tokens, pos, 0, blocks)], 64)
        pos += len(tokens)
        return int(np.argmax(model.step(batch, cache).logits.numpy()[0]))

    token = step(ids)
    ms, counted = [], []
    for _ in range(a.steps):
        before, t = store.misses, time.perf_counter()
        token = step([token])
        ms.append((time.perf_counter() - t) * 1e3)
        counted.append(store.misses - before)
    # a step's misses are counted at the start of the next one; the first steps compile and capture
    ms, misses = np.array(ms[20:-1]), np.array(counted[21:])
    print(f"{len(ms)} steps: median {np.median(ms):.2f} ms, {misses.mean():.1f} misses per step")
    if misses.std() > 0:
        slope, base = np.polyfit(misses, ms, 1)
        print(f"fit: {base:.2f} ms + {slope:.3f} ms per miss")

    model.use_graphs = False
    timing, events, launch = EventOptions(timing_enabled=True), [], dev.launch

    def timed(kernel, grid, *args):
        s = dev.stream()
        start = s.record(options=timing)
        launch(kernel, grid, *args)
        shape = tuple(args[1].shape) if len(args) > 1 and hasattr(args[1], "shape") else ()
        events.append((kernel._pyfunc.__name__, shape, start, s.record(options=timing)))
    for m in KERNEL_MODULES:
        importlib.import_module(f"qwen4_cutile.kernels.{m}").launch = timed
    times = defaultdict(list)
    for j in range(eager_steps):
        events.clear()
        token = step([token])
        if j >= skip:
            for name, shape, start, end in events:
                times[name, shape].append(end - start)
    n = eager_steps - skip
    print(f"\nkernels: {sum(map(sum, times.values())) / n:.2f} ms in {sum(map(len, times.values())) / n:.0f} launches per step")
    print(f"{'kernel':28s} {'2nd argument':18s} {'launches':>8s} {'ms':>7s} {'us each':>8s} {'GB/s':>5s}")
    for (name, shape), t in sorted(times.items(), key=lambda x: -sum(x[1]))[:25]:
        each = float(np.median(t))
        rate = f"{shape[0] * shape[1] * (1 + 4 / 128) / each / 1e6:5.0f}" if "_w8" in name else ""
        print(f"{name:28s} {str(shape):18s} {len(t) / n:8.0f} {sum(t) / n:7.3f} {each * 1e3:8.1f} {rate}")


if __name__ == "__main__":
    main()
