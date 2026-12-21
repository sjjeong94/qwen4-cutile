"""Zero-copy safetensors reader (numpy memmap). Supports BF16 as raw uint16.

safetensors' numpy backend can't represent bfloat16, so we parse the header
ourselves and expose tensors as memmaps with their on-disk bytes.
"""

import json
import struct
from pathlib import Path

import numpy as np

_DTYPES = {
    "BF16": np.uint16,  # raw bf16 bits
    "F16": np.float16,
    "F32": np.float32,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
}


class SafetensorsDir:
    """All *.safetensors in a model dir, addressable by tensor name."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        self._index: dict[str, tuple[Path, dict, int]] = {}
        self._maps: dict[Path, np.memmap] = {}
        for f in sorted(self.model_dir.glob("*.safetensors")):
            with open(f, "rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(n))
            header.pop("__metadata__", None)
            for name, meta in header.items():
                self._index[name] = (f, meta, 8 + n)

    def keys(self):
        return self._index.keys()

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def dtype(self, name: str) -> str:
        return self._index[name][1]["dtype"]

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._index[name][1]["shape"])

    def get(self, name: str) -> np.ndarray:
        """Memmapped array (BF16 -> uint16 bits). Read-only, no copy."""
        f, meta, base = self._index[name]
        mm = self._maps.get(f)
        if mm is None:
            mm = self._maps[f] = np.memmap(f, dtype=np.uint8, mode="r")
        s, e = meta["data_offsets"]
        return mm[base + s : base + e].view(_DTYPES[meta["dtype"]]).reshape(meta["shape"])

    def location(self, name: str) -> tuple[Path, int]:
        """(file, byte offset of the tensor's data) for reading it without the memmap."""
        f, meta, base = self._index[name]
        return f, base + meta["data_offsets"][0]

    def get_f32(self, name: str) -> np.ndarray:
        a = self.get(name)
        if self.dtype(name) == "BF16":
            return bf16_to_f32(a)
        return np.asarray(a, dtype=np.float32)


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even f32 -> bf16 bits (uint16)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    rounding = ((u >> 16) & 1) + 0x7FFF
    return ((u + rounding) >> 16).astype(np.uint16)
