"""The n-gram table in int4: 11.5 instead of 41 GB, so that more of its rows stay in the page cache.

A row of 128 values is 72 bytes, read at once: 64 bytes of codes and the bf16 scales of its 4 groups of 32 values. Codes and
scales are made as those of the experts (kernels/qwen4.py quantize_w4_mse): byte j of half t holds value j of group 2t in its low
nibble and of group 2t + 1 in its high one, as q + 8. The host turns rows back into bf16 when it has read them.
"""

import json
import logging
import os
import shutil
import time
from pathlib import Path

import numpy as np

from qwen4_cutile.kernels import qwen4 as Q
from qwen4_cutile.runtime.device import launch
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32, f32_to_bf16
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

log = logging.getLogger(__name__)
VERSION, GROUP, WIDTH = 1, 32, 128
GROUPS = WIDTH // GROUP
ROW_BYTES = WIDTH // 2 + 2 * GROUPS
LEAVE_FREE = 2 * 10**9          # bytes of the disk


def source_files(model_dir) -> list:
    """What tells whether a cache was made from this checkpoint."""
    return [[f.name, f.stat().st_size, int(f.stat().st_mtime)] for f in sorted(Path(model_dir).glob("*.safetensors"))]


def table_dir(model_dir) -> Path:
    """SERVE_QWEN4_NGRAM_CACHE, or ~/.cache/serve/<model dir name>-ngram-int4."""
    d = os.environ.get("SERVE_QWEN4_NGRAM_CACHE")
    return Path(d) if d else Path.home() / ".cache" / "serve" / f"{Path(model_dir).resolve().name}-ngram-int4"


def pack(rows: np.ndarray) -> np.ndarray:
    """bf16 bits [n, WIDTH] -> [n, ROW_BYTES] uint8, on the GPU."""
    n = len(rows)
    full = np.zeros((-(-n // 16) * 16, WIDTH), np.uint16)
    full[:n] = rows
    codes, scales = DT.empty((len(full), WIDTH // 2), "u8"), DT.empty((GROUPS, len(full)), "f32")
    launch(Q._quantize_w4_mse, (len(full) // 16, GROUPS // 2), DT.from_numpy(full, "bf16"), codes, scales, 16, GROUP)
    out = np.empty((n, ROW_BYTES), np.uint8)
    out[:, : WIDTH // 2] = codes.numpy()[:n]
    out[:, WIDTH // 2 :] = f32_to_bf16(scales.numpy().T[:n]).view(np.uint8).reshape(n, -1)
    return out


def unpack(packed: np.ndarray) -> np.ndarray:
    """[n, ROW_BYTES] uint8 -> bf16 bits [n, WIDTH]."""
    n, out = len(packed), np.empty((len(packed), WIDTH), np.uint16)
    for i in range(0, n, 512):          # (so many stay in the CPU's cache)
        out[i : i + 512] = _unpack(packed[i : i + 512])
    return out


def _unpack(packed: np.ndarray) -> np.ndarray:
    n = len(packed)
    codes = packed[:, : WIDTH // 2].reshape(n, GROUPS // 2, 1, GROUP)
    scales = bf16_to_f32(np.ascontiguousarray(packed[:, WIDTH // 2 :]).view(np.uint16)).reshape(n, GROUPS // 2, 2, 1)
    q = np.concatenate([codes & 15, codes >> 4], axis=2).view(np.int8) - np.int8(8)
    return f32_to_bf16((q * scales).reshape(n, WIDTH))


def build(model_dir, st: SafetensorsDir, names: list[str]) -> Path:
    """The file with the packed rows of these tensors, one after the other. Made if it is not there yet; meta.json is written last,
    so an interrupted build is done again."""
    d = table_dir(model_dir)
    shapes = [st.shape(n) for n in names]
    if any(s != shapes[0] or s[1] != WIDTH for s in shapes):
        raise ValueError(f"n-gram table: {WIDTH} values per row and equal parts expected, got {set(shapes)}")
    path, mf = d / "rows.bin", d / "meta.json"
    meta = {"version": VERSION, "group": GROUP, "mse_steps": Q.MSE_STEPS, "tensors": names, "rows": shapes[0][0],
            "source": source_files(model_dir)}
    size = len(names) * shapes[0][0] * ROW_BYTES
    if mf.exists() and json.loads(mf.read_text()) == meta and path.exists() and path.stat().st_size == size:
        return path
    d.mkdir(parents=True, exist_ok=True)
    mf.unlink(missing_ok=True)
    path.unlink(missing_ok=True)
    if (free := shutil.disk_usage(d).free) < size + LEAVE_FREE:
        raise OSError(f"the int4 n-gram table needs {size / 1e9:.1f} GB in {d}, and {LEAVE_FREE / 1e9:.0f} GB are left free there: "
                      f"{free / 1e9:.1f} GB available. --ngram-dtype bf16 does without it")
    log.info("quantizing the n-gram table to int4: %.1f GB in %s", size / 1e9, d)
    t = time.perf_counter()
    with open(path, "wb") as out:
        for k, name in enumerate(names):
            file, at = st.location(name)
            with open(file, "rb") as f:
                f.seek(at)
                rows = np.fromfile(f, np.uint16, shapes[k][0] * WIDTH).reshape(-1, WIDTH)
                os.posix_fadvise(f.fileno(), at, rows.nbytes, os.POSIX_FADV_DONTNEED)
            pack(rows).tofile(out)
            if k % 32 == 31:
                log.info("n-gram table: %d/%d parts (%.0f s)", k + 1, len(names), time.perf_counter() - t)
        out.flush()
        os.fsync(out.fileno())
        os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    assert path.stat().st_size == size
    mf.write_text(json.dumps(meta))
    return path
