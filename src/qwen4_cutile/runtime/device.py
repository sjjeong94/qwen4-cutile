"""Process-wide CUDA device / stream and a cuTile launch helper."""

import cuda.tile as ct
from cuda.bindings import driver
from cuda.core import Device

_device = None
_stream = None


def init(device_id: int = 0):
    global _device, _stream
    if _device is None:
        _device = Device(device_id)
        _device.set_current()
        _stream = _device.create_stream()
    return _device


def device():
    return init()


def stream():
    init()
    return _stream


def stream_handle() -> int:
    return int(stream().handle)


class use_stream:
    """`with use_stream(s):` sends every launch and copy that uses stream() to s (graph capture)."""

    def __init__(self, s):
        self.s = s

    def __enter__(self):
        global _stream
        self.prev, _stream = _stream, self.s
        return self.s

    def __exit__(self, *exc):
        global _stream
        _stream = self.prev


def sync():
    stream().sync()


def trim():
    """Give memory the pool holds for freed allocations back to the driver. The pool never releases
    on its own (its release threshold is the maximum), so after loading, the bf16 copies made while
    quantizing the weights (~3 GB on the 9B model) would otherwise stay reserved and out of reach of
    cuMemGetInfo, which sizes the KV cache."""
    sync()
    device().memory_resource.trim()


# GPU memory of the process that is not the pool's: the context (128 MiB), the kernels' code, graphs (206 MiB in all
# after requests of every size)
OUTSIDE_POOL = 256 * 2**20


def free_memory(margin: int = 0, limit: int | None = None) -> int:
    """Bytes of GPU memory that this process may still allocate (trim() first: what the pool holds does not count as free).
    margin: how much of the free memory to leave to other programs. limit: the most that the process may have in all."""
    _, free, _ = driver.cuMemGetInfo()
    room = free - margin
    if limit is not None:
        room = min(room, limit - OUTSIDE_POOL - device().memory_resource.attributes.reserved_mem_current)
    return room


def available_ram() -> int:
    """Bytes of host memory that can be taken without swapping."""
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) * 1024 for line in f if line.startswith("MemAvailable"))


def launch(kernel, grid, *args):
    """Launch a cuTile kernel on the process stream. grid: int or tuple (padded to 3D)."""
    if isinstance(grid, int):
        grid = (grid,)
    grid = tuple(int(g) for g in grid) + (1,) * (3 - len(grid))
    ct.launch(stream_handle(), grid, kernel, args)
