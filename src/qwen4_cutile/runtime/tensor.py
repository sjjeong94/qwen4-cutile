"""DeviceTensor: a minimal strided GPU tensor that cuTile accepts via __cuda_array_interface__.

bfloat16 has no numpy dtype: on the host it is represented as uint16 bits and
passed to cuTile with typestr "<V2", which cuTile maps to bfloat16.
"""

import math

import numpy as np
from cuda.core import Buffer

from qwen4_cutile.runtime import device as _dev
from qwen4_cutile.runtime.safetensors_io import bf16_to_f32, f32_to_bf16

# name -> (itemsize, typestr, host numpy dtype)
DTYPES = {
    "bf16": (2, "<V2", np.uint16),
    "f16": (2, "<f2", np.float16),
    "f32": (4, "<f4", np.float32),
    "i32": (4, "<i4", np.int32),
    "i64": (8, "<i8", np.int64),
    "u8": (1, "|u1", np.uint8),
    "i8": (1, "|i1", np.int8),
}


class Arena:
    """Bump allocator over one device buffer, for CUDA graph capture: while an arena is active
    (`with arena:`), DeviceTensor.empty hands out its memory, so the addresses a graph records stay
    valid. Nothing is freed; reset(mark) gives back everything allocated after mark()."""
    current = None
    ALIGN = 256

    def __init__(self, nbytes: int):
        self.buf = _dev.device().memory_resource.allocate(nbytes, stream=_dev.stream())
        self.base, self.size, self.off, self.peak = int(self.buf.handle), nbytes, 0, 0

    def alloc(self, nbytes: int) -> int:
        off = -(-self.off // self.ALIGN) * self.ALIGN
        if off + nbytes > self.size:
            raise MemoryError(f"arena of {self.size} bytes is full ({off} + {nbytes})")
        self.off = off + nbytes
        self.peak = max(self.peak, self.off)
        return self.base + off

    def mark(self) -> int:
        return self.off

    def reset(self, mark: int):
        self.off = mark

    def __enter__(self):
        assert Arena.current is None
        Arena.current = self
        self.off = 0
        return self

    def __exit__(self, *exc):
        Arena.current = None


class Workspace:
    """Allocator over fixed regions of device memory for a prefill step's temporaries, so that the memory can hold
    something else between such steps. While one is `current`, DeviceTensor.empty takes memory from it (from the
    memory pool if nothing fits). A freed piece is reused at once: every kernel that uses these tensors runs on the
    process stream, in order."""
    current = None
    ALIGN = 256

    class Piece:
        __slots__ = ("ws", "at", "size")

        def __init__(self, ws, at, size):
            self.ws, self.at, self.size = ws, at, size

        def __del__(self):
            self.ws._free(self.at, self.size)

    def __init__(self, regions: list[tuple[int, int]]):
        """regions: (address, bytes)."""
        self.holes = {at: n for at, n in regions if n > 0}
        self.live = self.missed = 0      # pieces in use; bytes that did not fit

    def alloc(self, nbytes: int):
        n = -(-nbytes // self.ALIGN) * self.ALIGN
        size, at = min(((size, at) for at, size in self.holes.items() if size >= n), default=(0, 0))
        if not size:
            self.missed += nbytes
            return None
        del self.holes[at]
        if size > n:
            self.holes[at + n] = size - n
        self.live += 1
        return self.Piece(self, at, n)

    def _free(self, at: int, n: int):
        self.live -= 1
        n += self.holes.pop(at + n, 0)
        before = next((a for a, size in self.holes.items() if a + size == at), None)
        if before is None:
            self.holes[at] = n
        else:
            self.holes[before] += n

    class paused:
        """`with Workspace.paused():` for tensors that outlive the step."""

        def __enter__(self):
            self.ws, Workspace.current = Workspace.current, None

        def __exit__(self, *exc):
            Workspace.current = self.ws


def _contig_strides(shape):
    strides, acc = [], 1
    for d in reversed(shape):
        strides.append(acc)
        acc *= d
    return tuple(reversed(strides))


class DeviceTensor:
    __slots__ = ("buf", "ptr", "shape", "strides", "dtype")

    def __init__(self, buf, ptr, shape, strides, dtype):
        self.buf = buf          # owning cuda.core Buffer (kept alive by views)
        self.ptr = ptr          # device address of element [0, 0, ...]
        self.shape = tuple(int(s) for s in shape)
        self.strides = tuple(int(s) for s in strides)  # in elements
        self.dtype = dtype

    # ---- construction ---------------------------------------------------
    @classmethod
    def empty(cls, shape, dtype="bf16"):
        if isinstance(shape, int):
            shape = (shape,)
        nbytes = max(1, math.prod(shape) * DTYPES[dtype][0])
        if Arena.current is not None:
            a = Arena.current
            return cls(a.buf, a.alloc(nbytes), shape, _contig_strides(shape), dtype)
        if Workspace.current is not None:
            piece = Workspace.current.alloc(nbytes)
            if piece is not None:
                return cls(piece, piece.at, shape, _contig_strides(shape), dtype)
        buf = _dev.device().memory_resource.allocate(nbytes, stream=_dev.stream())
        return cls(buf, int(buf.handle), shape, _contig_strides(shape), dtype)

    @classmethod
    def zeros(cls, shape, dtype="bf16"):
        t = cls.empty(shape, dtype)
        t.zero_()
        return t

    @classmethod
    def from_numpy(cls, arr, dtype=None, sync=True):
        """Upload. dtype='bf16' converts float arrays (or takes uint16 bits as-is)."""
        arr = np.asarray(arr)
        if dtype is None:
            dtype = {np.float32: "f32", np.float16: "f16", np.int32: "i32", np.int64: "i64",
                     np.uint8: "u8", np.int8: "i8", np.uint16: "bf16"}[arr.dtype.type]
        if dtype == "bf16" and arr.dtype != np.uint16:
            arr = f32_to_bf16(arr)
        arr = np.ascontiguousarray(arr, dtype=DTYPES[dtype][2])
        t = cls.empty(arr.shape, dtype)
        t.copy_from_host(arr, sync=sync)
        return t

    # ---- host transfer ----------------------------------------------------
    INLINE, MAX_PIECES = 1 << 16, 16      # see copy_from_host

    def copy_from_host(self, arr, sync=True):
        assert self.is_contiguous()
        arr = np.ascontiguousarray(arr)
        assert arr.nbytes == self.nbytes, (arr.nbytes, self.nbytes)
        # Copies of up to 64 KB travel with the commands. A larger one waits for the copy engine, behind the
        # experts queued there, so a small array is sent in pieces (1K prompt: 0.36 -> 0.29 s).
        n = self.nbytes
        piece = self.INLINE if n <= self.MAX_PIECES * self.INLINE else n
        for at in range(0, n, piece):
            m = min(piece, n - at)
            Buffer.from_handle(self.ptr + at, m).copy_from(Buffer.from_handle(arr.ctypes.data + at, m), stream=_dev.stream())
        if sync:
            _dev.sync()

    def numpy(self, raw=False):
        """Download. bf16 is returned as float32 unless raw=True (uint16 bits)."""
        t = self if self.is_contiguous() else self.contiguous()
        arr = np.empty(t.shape, DTYPES[t.dtype][2])
        Buffer.from_handle(t.ptr, t.nbytes).copy_to(
            Buffer.from_handle(arr.ctypes.data, arr.nbytes), stream=_dev.stream())
        _dev.sync()
        if t.dtype == "bf16" and not raw:
            return bf16_to_f32(arr)
        return arr

    def zero_(self):
        assert self.is_contiguous()
        Buffer.from_handle(self.ptr, self.nbytes).fill(0, stream=_dev.stream())
        return self

    def copy_(self, src: "DeviceTensor"):
        assert self.is_contiguous() and src.is_contiguous() and self.nbytes == src.nbytes
        Buffer.from_handle(self.ptr, self.nbytes).copy_from(
            Buffer.from_handle(src.ptr, src.nbytes), stream=_dev.stream())
        return self

    def contiguous(self):
        if self.is_contiguous():
            return self
        raise NotImplementedError("non-contiguous download not supported")

    # ---- views -------------------------------------------------------------
    @property
    def itemsize(self):
        return DTYPES[self.dtype][0]

    @property
    def numel(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.numel * self.itemsize

    @property
    def ndim(self):
        return len(self.shape)

    def is_contiguous(self):
        return self.strides == _contig_strides(self.shape)

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        assert self.is_contiguous()
        if -1 in shape:
            known = math.prod(s for s in shape if s != -1)
            shape = tuple(self.numel // known if s == -1 else s for s in shape)
        assert math.prod(shape) == self.numel, (shape, self.shape)
        return DeviceTensor(self.buf, self.ptr, shape, _contig_strides(shape), self.dtype)

    def as_strided(self, shape, strides, offset=0):
        """View with explicit shape/strides (elements), offset in elements."""
        return DeviceTensor(self.buf, self.ptr + offset * self.itemsize, shape, strides, self.dtype)

    def __getitem__(self, idx):
        """Basic slicing along leading dims: int or step-1 slice per dim."""
        if not isinstance(idx, tuple):
            idx = (idx,)
        ptr, shape, strides = self.ptr, list(self.shape), list(self.strides)
        out_shape, out_strides = [], []
        for d, ix in enumerate(idx):
            if isinstance(ix, slice):
                start, stop, step = ix.indices(shape[d])
                assert step == 1
                ptr += start * strides[d] * self.itemsize
                out_shape.append(max(0, stop - start))
                out_strides.append(strides[d])
            else:
                ix = int(ix)
                if ix < 0:
                    ix += shape[d]
                assert 0 <= ix < shape[d]
                ptr += ix * strides[d] * self.itemsize
        out_shape += shape[len(idx):]
        out_strides += strides[len(idx):]
        return DeviceTensor(self.buf, ptr, out_shape, out_strides, self.dtype)

    @property
    def __cuda_array_interface__(self):
        return {
            "shape": self.shape,
            "typestr": DTYPES[self.dtype][1],
            "data": (self.ptr, False),
            "strides": None if self.is_contiguous() else tuple(s * self.itemsize for s in self.strides),
            "version": 3,
        }

    def __repr__(self):
        return f"DeviceTensor(shape={self.shape}, dtype={self.dtype}, strides={self.strides})"
