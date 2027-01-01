"""Qwen4-35B-A3B text model on GPU: every op a cuTile kernel, experts cached.

ForwardBatch in, StepResult out (model/batch.py), as the engine schedules it.

Where the weights live (113.6 GB of bf16 does not fit a 16 GB GPU):
  * GPU: every dense weight (int8 by default) and an LRU cache of int4 routed experts that fills
    the memory left after the KV cache reserve (ExpertStore).
  * Pinned host memory: all 10240 routed experts as int4 (16.6 GB; quantized once into a cache on
    disk, see build_expert_cache). The expert GEMMs read an uncached expert straight from there;
    decode's GEMMs store what they read in spare GPU slots for later steps, and prefill copies them in first
    (so each prefill MoE layer syncs once for the routing), some already during the layer before.
  * Host memmap of the checkpoint: the token embedding (one row per token) and the 41 GB hashed
    n-gram table of the PLE layer (16 rows of 128 per token), both looked up on the host.

Model layout (HF Qwen4MoeTextModel; model/qwen4_reference.py is the readable version):
  * The residual is 4 streams of 2048 (kept in f32). Before every block a GatedResidual reads
    one 2048 mix of the streams; the block's output goes back into every stream with a weight.
  * Layer 1 first adds the PLE term (gated n-gram embedding + dilated causal conv).
  * 30 Gated DeltaNet layers (output gate sigmoid), 10 sparse-attention layers, MoE everywhere
    (256 experts, top 8, plus a sigmoid-gated shared expert).

Sparse attention (QSA): every attention layer's indexer keeps one key per group of 4 positions; a query
past indexer_budget + 3 tokens attends to the best indexer_budget / 4 complete groups and its own
group (kernels/indexer.py). Below that every key is selected, so the indexer only stores its keys.

Prefix caching (engine/prefix_cache.py): snapshots hold the GDN conv and recurrent state and the PLE
conv state; the n-gram context is rebuilt from the prompt (Qwen4Cache.load_host_state).

Images: the embeddings of their tokens come from model/vision.py, by way of the host (SeqInput.embeds).
"""

import copy
import ctypes
import gc
import json
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import time
from pathlib import Path

import numpy as np
from cuda.core import Buffer, LegacyPinnedMemoryResource
from cuda.core.utils import copy_batch

from qwen4_cutile.kernels import attention, elementwise, gdn, indexer, norm
from qwen4_cutile.kernels import qwen4 as Q
from qwen4_cutile.kernels.common import pad16
from qwen4_cutile.kernels.gemm import A8_ROWS, G4, GROUP, Q4Weight, QAct, QWeight, matmul, matmul_silu_mul, quantize_act
from qwen4_cutile.model.config import Qwen4Config
from qwen4_cutile.model.batch import PREFILL_BQ, ForwardBatch, StepResult, select_rows
from qwen4_cutile.model import ngram_table
from qwen4_cutile.model.dflash2 import DFlash2
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32, f32_to_bf16
from qwen4_cutile.runtime.tensor import DTYPES, Arena, Workspace, _contig_strides
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

log = logging.getLogger("qwen4_cutile.qwen4")
PREFIX = "model.language_model."
DC = 272   # rows of a hyper-connection "down" GEMM: 256 mix + 4 inject logits, padded to 16


def pinned(shape, dtype, dt_dtype=None):
    """Page-locked host array (H2D copies at full PCIe speed, asynchronously): (buffer, numpy view,
    DeviceTensor view of the same memory, which kernels can read over PCIe, or None)."""
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    buf = LegacyPinnedMemoryResource().allocate(n)
    arr = np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(int(buf.handle))).view(dtype).reshape(shape)
    view = None
    if dt_dtype is not None:
        view = DT(buf, int(buf.handle), tuple(shape), _contig_strides(tuple(shape)), dt_dtype)
    return buf, arr, view


# --------------------------------------------------------------------- experts

KEYS = {"gu_p": np.uint8, "gu_s": np.float32, "dn_p": np.uint8, "dn_s": np.float32}
CACHE_VERSION = 1
# In memory the scales are bf16, two in an int32 (kernels/qwen4.py pack_scales): 3% smaller experts, so 3% more
# of them on the GPU. The files keep the f32 scales.
MEM = {k: (np.uint8, "u8") if k.endswith("_p") else (np.int32, "i32") for k in KEYS}


def expert_shapes(cfg: Qwen4Config) -> dict:
    I, H = cfg.moe_intermediate_size, cfg.hidden_size
    return {"gu_p": (2 * I, H // 2), "gu_s": (H // G4, 2 * I), "dn_p": (H, I // 2), "dn_s": (I // G4, H)}


def expert_cache_dir(model_dir) -> Path:
    """Where the int4 experts are kept between runs (17 GB): SERVE_QWEN4_EXPERT_CACHE, or
    ~/.cache/serve/<model dir name>-experts-int4."""
    d = os.environ.get("SERVE_QWEN4_EXPERT_CACHE")
    return Path(d) if d else Path.home() / ".cache" / "serve" / f"{Path(model_dir).resolve().name}-experts-int4"


def _cache_meta(cfg: Qwen4Config, model_dir) -> dict:
    return {"version": CACHE_VERSION, "mse_steps": Q.MSE_STEPS, "group": G4,
            "shapes": {k: [cfg.num_hidden_layers, cfg.num_experts, *v] for k, v in expert_shapes(cfg).items()},
            "source": ngram_table.source_files(model_dir)}


def build_expert_cache(cfg: Qwen4Config, model_dir, st: SafetensorsDir | None = None, mtp: bool = False) -> Path:
    """Quantize every routed expert to int4 (kernels/qwen4.py quantize_w4_mse) into the cache dir
    unless it is there already: one file per array, [layers, experts, ...] each, and meta.json
    (written last, so an interrupted build is redone). Uses no pinned memory. mtp: the MTP layer's
    experts instead (mtp_*.bin, mtp_meta.json; one layer)."""
    d = expert_cache_dir(model_dir)
    meta = _cache_meta(cfg, model_dir)
    if mtp:
        prefixes, name = ["mtp.layers.0.mlp.experts."], "mtp_{}"
        meta["shapes"] = {k: [1, *v[1:]] for k, v in meta["shapes"].items()}
    else:
        prefixes, name = [f"{PREFIX}layers.{i}.mlp.experts." for i in range(cfg.num_hidden_layers)], "{}"
    mf = d / (name.format("meta") + ".json")
    if mf.exists() and json.loads(mf.read_text()) == meta:
        return d
    d.mkdir(parents=True, exist_ok=True)
    mf.unlink(missing_ok=True)
    st = st or SafetensorsDir(model_dir)
    E = cfg.num_experts
    files = {k: open(d / (name.format(k) + ".bin"), "wb") for k in KEYS}
    t = time.perf_counter()
    try:
        for i, p in enumerate(prefixes):
            for wname, kp, ks in (("gate_up_proj", "gu_p", "gu_s"), ("down_proj", "dn_p", "dn_s")):
                w = st.get(p + wname)                             # [E, N, K] bf16 bits (memmap)
                N, K = w.shape[1:]
                q = Q.quantize_w4_mse(DT.from_numpy(np.ascontiguousarray(w.reshape(E * N, K)), "bf16"))
                q.p.numpy().tofile(files[kp])                     # [E*N, K/2] = [E, N, K/2]
                sc = q.scale.numpy()                              # [K/G, E*N]
                np.ascontiguousarray(sc.reshape(K // G4, E, N).transpose(1, 0, 2)).tofile(files[ks])
                del q, w
            if i % 10 == 9:
                log.info("experts: %d/%d layers quantized to int4 (%.0f s)", i + 1, len(prefixes),
                         time.perf_counter() - t)
    finally:
        for f in files.values():
            f.close()
    for k in KEYS:
        want = int(np.prod(meta["shapes"][k])) * np.dtype(KEYS[k]).itemsize
        assert (d / (name.format(k) + ".bin")).stat().st_size == want, k
    mf.write_text(json.dumps(meta))
    log.info("int4 %sexperts cached in %s", "MTP " if mtp else "", d)
    return d


def open_expert_cache(cfg: Qwen4Config, model_dir) -> dict:
    """Read-only memmaps of a built cache (build_expert_cache), {key: [layers, experts, ...]}."""
    d = expert_cache_dir(model_dir)
    meta = json.loads((d / "meta.json").read_text())
    return {k: np.memmap(d / f"{k}.bin", KEYS[k], "r", shape=tuple(meta["shapes"][k])) for k in KEYS}


def _read_into(path: Path, dst: np.ndarray, chunk: int = 256 << 20):
    """File -> dst (pinned), dropping the file's pages from the page cache as it goes."""
    mv = memoryview(dst.reshape(-1).view(np.uint8))
    with open(path, "rb", buffering=0) as f:
        fd, off = f.fileno(), 0
        while off < len(mv):
            n = f.readinto(mv[off : off + chunk])
            assert n, path
            os.posix_fadvise(fd, off, n, os.POSIX_FADV_DONTNEED)
            off += n


def _read_scales(path: Path, dst: np.ndarray, groups: int):
    """f32 scales [layers, experts, groups, N] in a file -> dst (pinned), packed as bf16 pairs."""
    _, E, _, N = dst.shape
    with open(path, "rb") as f:
        for i in range(len(dst)):
            off = f.tell()
            dst[i] = Q.pack_scales(np.fromfile(f, np.float32, E * groups * N).reshape(E, groups, N))
            os.posix_fadvise(f.fileno(), off, f.tell() - off, os.POSIX_FADV_DONTNEED)


def dequantize_expert(arrays: dict, i: int, e: int):
    """(gate_up [2I, H], down [H, I]) float32 of layer i's expert e, as the GPU computes with them.
    arrays: ExpertStore.host (packed bf16 scales) or open_expert_cache (f32 scales, rounded here)."""
    def deq(p, sc):
        sc = np.asarray(sc)
        sc = Q.unpack_scales(sc if sc.dtype == np.int32 else Q.pack_scales(sc)).T       # [N, K/G]
        n, k2 = p.shape
        w = np.empty((n, 2 * k2), np.float32)
        for r in range(0, n, 64):       # (64 rows stay in the CPU's cache: 5 ms per expert, all at once 17)
            b = np.asarray(p[r : r + 64]).reshape(-1, k2 // G4, 1, G4)
            x = np.concatenate([b & 15, b >> 4], axis=2).astype(np.float32) - 8         # [R, K/2G, 2, G]
            x *= sc[r : r + 64].reshape(len(b), -1, 2, 1)
            w[r : r + 64] = bf16_to_f32(f32_to_bf16(x.reshape(len(b), -1)))
        return w
    a = arrays
    return deq(a["gu_p"][i, e], a["gu_s"][i, e]), deq(a["dn_p"][i, e], a["dn_s"][i, e])


class Readback:
    """Copies a small i32 tensor to the host, into pinned memory used again by the next copy."""

    def __init__(self):
        self.buf = self.arr = None

    def start(self, t: DT):
        """Start copying t. Returns a function that waits for it, but not for what is launched after this call."""
        n = t.nbytes // 4
        if self.arr is None or self.arr.size < n:
            dev.sync()
            self.buf, self.arr, _ = pinned((n,), np.int32)
        a = self.arr[:n]
        Buffer.from_handle(t.ptr, t.nbytes).copy_to(Buffer.from_handle(a.ctypes.data, a.nbytes), stream=dev.stream())
        done = dev.stream().record()

        def read() -> np.ndarray:
            done.sync()
            return a.reshape(t.shape).copy()
        return read


class ExpertStore:
    """Routed experts: int4 (gemm.Q4Weight layout per expert) in pinned host memory, and a GPU cache
    of `num_slots` experts with LRU replacement. Loaded from the int4 cache (build_expert_cache).

    Per expert: gate_up packed [2I, K/2] u8 + scale pairs [K/G/2, 2I] i32, down packed [H, I/2] u8 + scale
    pairs [I/G/2, H] i32 (1.62 MB). The GPU pools stack slots along the first axis (kernels/qwen4.py).

    The expert GEMMs look each expert's slot up in a device table (slot_dev [L, E], -1: not cached)
    and read an uncached expert straight from host memory over PCIe. So a step can run without the
    host knowing the routing (decode), and the cache is kept up to date between steps: the GEMMs store
    the experts they read from host memory in spare slots (allocate), and maintain() reads the previous
    step's routing, enters those, and copies the other experts it missed into LRU slots on a copy
    stream. A slot is taken from the table before its copy starts (after the kernels that may still
    read it), and the new expert is entered only once its copy is done. A prefill step sees each layer's
    routing before its expert GEMMs, and copies the missing experts in for them (begin_prefill,
    ensure, end_prefill)."""

    MAX_ADMIT = 128   # experts copied in per step at most (a burst would hold the copy engine)
    FILTER_SEQS = 4   # a step of at least this many requests copies in only the experts
    ADMIT_WINDOW = 4  # that were also missed in one of this many steps before it (see _admit)
    SPARE = 4         # empty slots per layer, which decode's expert GEMMs fill themselves (see allocate)
    # Slots from these on share their memory with DeltaNet states (lend_states), prefill steps (workspace), KV blocks (lend)
    first_state = first_work = first_shared = 1 << 30
    with_states = 0         # how many share it with states

    def __init__(self, cfg: Qwen4Config, model_dir, st: SafetensorsDir | None = None, mtp: bool = False):
        """mtp: the MTP layer's experts too, as layer num_hidden_layers (they share the GPU cache, so
        they leave it while MTP is not used)."""
        L = cfg.num_hidden_layers
        self.main_layers = L
        self.L, self.E, self.K = L + mtp, cfg.num_experts, cfg.num_experts_per_tok
        files = expert_shapes(cfg)
        self.shapes = {k: (a, b) if k.endswith("_p") else (a // 2, b) for k, (a, b) in files.items()}
        d = build_expert_cache(cfg, model_dir, st)
        if mtp:
            build_expert_cache(cfg, model_dir, st, mtp=True)
        t = time.perf_counter()
        self.host, self.host_dt, self._bufs = {}, {}, []
        for k, (a, b) in self.shapes.items():
            buf, arr, view = pinned((self.L, self.E, a, b), *MEM[k])
            self._bufs.append(buf)
            read = _read_into if k.endswith("_p") else lambda path, dst: _read_scales(path, dst, files[k][0])
            read(d / f"{k}.bin", arr[:L])
            if mtp:
                read(d / f"mtp_{k}.bin", arr[L:])
            self.host[k] = arr
            self.host_dt[k] = view.view(self.L * self.E * a, b)
        log.info("int4 experts read into pinned memory in %.1f s", time.perf_counter() - t)
        self.bytes_per_expert = sum(int(np.prod(s)) * np.dtype(MEM[k][0]).itemsize for k, s in self.shapes.items())
        self.num_slots = 0
        self.hits = self.misses = 0

    def dequantize(self, i: int, e: int):
        return dequantize_expert(self.host, i, e)

    def close(self):
        """Free the pinned host copy now (the arrays in self.host must not be used after this)."""
        dev.sync()
        if self.num_slots:
            self.copy_stream.sync()
        self.host, self.host_dt = {}, {}
        for b in self._bufs:
            b.close()
        self._bufs = []

    def _least(self, shared: int, work: int) -> int:
        """The slots that any step can do with. The KV cache and a prefill step may use all of theirs (shared, work: see
        allocate). Of the others, SPARE per layer are empty, a decode step may fill those and need as many new ones, and the
        copies of two steps may be under way."""
        return shared + work + 2 * self.main_layers * self.SPARE + 2 * self.MAX_ADMIT

    def slots_in(self, room: int, shared: int = 0, work: int = 0) -> int:
        """The slots that fit into this many bytes, if they suffice for any step."""
        n, least = int(room // self.bytes_per_expert), self._least(shared, work)
        if n < least:
            raise MemoryError(f"the GPU memory for experts holds {max(0, n)} of them, and at least {least} are needed: "
                              f"{(least * self.bytes_per_expert - room) / 2**30:.1f} GB more, or less for the rest with a "
                              "smaller --max-num-batched-tokens, or --max-model-len and --max-num-seqs")
        return n

    KV_SHARE = 0.3      # of the slots, at most, for KV blocks beyond those that have to be

    def share(self, room: int, shared: int, work: int, most: int = 0, rest: int = 0) -> tuple[int, int]:
        """(slots, shared ones) that fit into this many bytes, with up to `most` shared instead of `shared` if there are enough
        of all. rest: bytes that each of those KV blocks takes outside of its slot."""
        slots = self.slots_in(room, shared, work)
        most = min(most, int(self.KV_SHARE * slots))
        while most > shared:
            n = int((room - (most - shared) * rest) // self.bytes_per_expert)
            if n >= self._least(most, work):
                return n, most
            most -= 16
        return slots, shared

    def allocate(self, num_slots: int, max_tokens: int = 16, shared: int = 0, work: int = 0,
                 states: tuple[int, int] = (0, 0)):
        """GPU pools for num_slots experts, filled evenly across layers (the LRU takes over from there).
        max_tokens: the most tokens of a step that runs without syncing (routing buffer rows).
        shared: the last slots, whose memory the KV cache uses too. They are the KV cache's until lend().
        work: the slots before those, whose memory prefill steps use for their temporaries (see workspace).
        states: (state slots of the Qwen4Cache, slots that each shares its memory with), before those. They are the
        cache's until lend_states()."""
        S = self.num_slots = num_slots
        self.shared, self.first_shared = shared, S - shared
        self.work, self.first_work = work, S - shared - work
        self.per_state, self.with_states = states[1], states[0] * states[1]
        self.first_state = self.first_work - self.with_states
        self.pool = {}
        for k, (a, b) in self.shapes.items():
            self.pool[k] = DT.empty((S * a, b), MEM[k][1])
        self._init_table()
        self.slot_dev = DT.empty((self.L, self.E), "i32")
        self.free = [*range(self.first_shared - 1, self.first_work - 1, -1), *range(self.first_state - 1, -1, -1)]
        per = min(self.first_state // self.L, self.E)
        for e in range(per):
            keys = np.arange(self.L) * self.E + e
            slots = self._take_slots(self.L)
            self._copy(keys, slots, dev.stream())
            self._enter(keys, slots)
        # A decode step's GEMMs store the experts they read from host memory in the layer's spare slots
        # (kernels/qwen4.py moe_fill_plan), so those cross PCIe once and not again for the cache; maintain()
        # then enters them and empties other slots. Not the MTP layer: it runs several times per step, and
        # only the last pass would be seen.
        self.spare = np.full((self.L, self.SPARE), -1, np.int32)
        self.spare_dev = DT.empty((self.L, self.SPARE), "i32")
        self.spare[: self.main_layers] = self._take_slots(self.main_layers * self.SPARE, own=True).reshape(-1, self.SPARE)
        self.fill_dev = DT.zeros((self.L, self.SPARE), "i32")
        self._fill_buf, self.fill_host, _ = pinned((self.L, self.SPARE), np.int32)
        self._upload()
        self.copy_stream = dev.device().create_stream()
        self.max_tokens = max_tokens
        # zeros: a layer's row is read every step, also before it is first written (the MTP layer's
        # is written after the step's read-back, so maintain() sees the MTP's routing one step late)
        self.routes_dev = DT.zeros((self.L, max_tokens * self.K), "i32")
        self._routes_buf, self.routes_host, _ = pinned((self.L, max_tokens * self.K), np.int32)
        self.routes_event, self.routes_n, self.routes_seqs = None, 0, 0
        dev.sync()

    # ---- helpers
    def slot_bytes(self, k: str) -> int:
        return self.shapes[k][0] * self.shapes[k][1] * np.dtype(MEM[k][0]).itemsize

    def layer(self, i: int):
        """(slot table row, gate_up pool, down pool, gate_up host, down host) for the GEMMs of layer i."""
        E, sh, h = self.E, self.shapes, self.host_dt
        rows = lambda k: h[k][i * E * sh[k][0] : (i + 1) * E * sh[k][0]]
        return (self.slot_dev[i], (self.pool["gu_p"], self.pool["gu_s"]), (self.pool["dn_p"], self.pool["dn_s"]),
                (rows("gu_p"), rows("gu_s")), (rows("dn_p"), rows("dn_s")))

    # An expert's key is layer * E + expert. Every slot is in one place: `free`, `ring`, `staged` (a prefill
    # step's), `spare`, `pending` (being copied into), the KV cache's, or cached: holding expert key_at[s] and
    # last used at used_at[s] (NEVER: not cached, so no candidate for eviction).
    NEVER = np.iinfo(np.int64).max

    def _init_table(self):
        self.slot_of = np.full((self.L, self.E), -1, np.int32)
        self.key_at = np.full(self.num_slots, -1, np.int32)
        self.used_at = np.full(self.num_slots, self.NEVER, np.int64)
        self.clock = 0
        self.free = []
        self.ring, self.staged = [], {}       # prefill slots: free ones, and layer -> (copy event, {expert: slot})
        self.uncopied = {}                    # (layer, expert) -> slot assigned by ensure(), copy not started
        self.ahead, self.last_layer = 0, -1   # experts prefetched per layer, and the last layer of the step
        self.prefilling = False               # between begin_prefill() and end_prefill()
        self.usage = np.zeros((self.L, self.E), np.float32)      # how often recent prefill chunks used it
        self.popular = np.zeros(self.L * self.E, np.float32)     # how often the last 100 requests or so did (see fill)
        self.to_fill = 0                      # experts that fill() may still copy in before the next step
        self.step = 0                         # decode steps counted, and the last one that missed each expert
        self.last_miss = np.full(self.L * self.E, -(1 << 30), np.int64)
        self.taken = 0                        # work slots the workspace has now
        self.pending = []                     # (copy-done event, keys, slots)
        self.inflight = np.zeros(self.L * self.E, bool)          # keys in pending

    def _copy(self, keys, slots, stream):
        """Copy experts from host memory into slots, in one call (4 arrays each)."""
        src, dst = [], []
        for key, s in zip(np.asarray(keys).tolist(), np.asarray(slots).tolist()):
            for k in self.shapes:
                n = self.slot_bytes(k)
                src.append(Buffer.from_handle(self.host[k].ctypes.data + key * n, n))
                dst.append(Buffer.from_handle(self.pool[k].ptr + s * n, n))
        if src:
            copy_batch(stream, src, dst)

    def _enter(self, keys, slots, first_out=False):
        """slots now hold these experts, as the most recently used ones (first_out: the first victims)."""
        self.clock += 1
        self.slot_of.reshape(-1)[keys] = slots
        self.key_at[slots] = keys
        self.used_at[slots] = -self.clock if first_out else self.clock

    def _drop(self, slots):
        """Take these cached slots out of the table."""
        self.slot_of.reshape(-1)[self.key_at[slots]] = -1
        self.used_at[slots] = self.NEVER

    def _take_slots(self, n: int, keep=None, own=False) -> np.ndarray:
        """n free slots, or the least recently used ones, taken out of the table. keep: keys to evict only
        if nothing else is left. own: none that shares its memory with something else."""
        F = self.first_state if own else self.num_slots
        got = []
        if own:
            at = [j for j, s in enumerate(self.free) if s < F][-n:] if n else []
            for j in reversed(at):
                got.append(self.free.pop(j))
        else:
            while self.free and len(got) < n:
                got.append(self.free.pop())
        n -= len(got)
        if n:
            at = self.used_at[:F]
            if keep is not None:
                s = self.slot_of.reshape(-1)[keep]
                s = s[(s >= 0) & (s < F)]
                s = s[at[s] != self.NEVER]
                at = at.copy()
                at[s] += self.NEVER // 2
            old = np.argpartition(at, n - 1)[:n] if n < len(at) else np.arange(len(at))
            assert len(old) == n and at[old].max() < self.NEVER, "no slot to evict"
            self._drop(old)
            got += old.tolist()
        return np.array(got, np.int64)

    # ---- slots shared with the KV cache
    # KV block b and slot first_shared + b are the same memory (Qwen4Cache), so KV blocks no request uses hold
    # experts. Both calls come between steps, when no prefill ring is out.
    def lend(self, blocks):
        """The KV cache does not use these blocks now: cache experts there. Copies into them wait for the
        kernels launched before (maintain, begin_prefill), which may still read the KV."""
        self.free += [self.first_shared + b for b in blocks]

    def reclaim(self, n: int) -> list[int]:
        """n lent blocks back for the KV cache, zeroed: empty ones first, then those of the least recently
        used experts (host memory has every expert, so nothing is saved)."""
        assert not self.ring and not self.staged
        F = self.first_shared
        self._apply_done()
        there = lambda: sum(s >= F for s in self.free) + np.count_nonzero(self.used_at[F:] != self.NEVER)
        if there() < n:
            self._move_spares(np.arange(F, self.num_slots))
        if there() < n:
            self._apply_done(wait=True)            # the others are being copied into
        slots = [s for s in self.free if s >= F][:n]
        taken = set(slots)
        self.free = [s for s in self.free if s not in taken]
        m = n - len(slots)
        if m:
            old = np.argsort(self.used_at[F:], kind="stable")[:m] + F
            assert self.used_at[old].max() < self.NEVER
            self._drop(old)
            slots += old.tolist()
        self._upload()       # on the compute stream: after the kernels that read these experts, before KV writes
        for s in slots:
            self._zero(s)    # the MTP's KV has positions that are read but were never written: no NaNs there
        return [s - F for s in slots]

    # ---- slots shared with the temporaries of prefill steps
    def workspace(self, n: int):
        """The memory of the first n work slots for a prefill step's temporaries (Workspace.current), or n = 0:
        back to the cache. Between steps, when no prefill ring is out. The experts there move to the slots of
        less recently used ones."""
        assert not self.ring and not self.staged
        n = min(n, self.work)
        if n <= self.taken and (n or not self.taken):
            return
        if Workspace.current is not None:
            if Workspace.current.live:
                gc.collect()              # (an exception's traceback)
                if Workspace.current.live:
                    log.warning("%d tensors of the last prefill step are still in use", Workspace.current.live)
                    return
            Workspace.current = None
        W = self.first_work
        if n == 0:
            self.free += range(W, W + self.taken)
            self.taken = 0
            return
        self._empty(np.arange(W + self.taken, W + n))
        self.taken = n
        Workspace.current = Workspace([(t.ptr + W * a * t.shape[1] * t.itemsize, n * a * t.shape[1] * t.itemsize)
                                       for t, (a, _) in zip(self.pool.values(), self.shapes.values())])

    # ---- slots shared with DeltaNet states
    # State slot j of the Qwen4Cache is the same memory as per_state slots from first_state + j * per_state on.
    def _of_states(self, states) -> np.ndarray:
        return (self.first_state + np.asarray(states, np.int64)[:, None] * self.per_state + np.arange(self.per_state)).reshape(-1)

    def lend_states(self, states: list[int]):
        """No request uses these state slots now: cache experts there (as lend)."""
        self.free += self._of_states(states).tolist()

    def reclaim_states(self, states: list[int]):
        """Lent state slots back for the cache, with any content. Between steps, when no prefill ring is out. The experts there
        move to the slots of less recently used ones."""
        assert not self.ring and not self.staged
        self._empty(self._of_states(states))

    def _empty(self, slots: np.ndarray):
        """Before these slots are used for something else (see _clear), whatever they hold now."""
        self._move_spares(slots)
        self._apply_done(wait=bool(self.pending))
        self._clear(slots)

    def _move_spares(self, slots: np.ndarray):
        """Before these slots are used for something else: the spare ones there become free, and others spare."""
        there = lambda: np.nonzero(np.isin(self.spare, slots))
        if len(there()[0]):
            self.maintain()         # the last step's GEMMs may have stored experts in them
            at = there()
            old = self.spare[at].tolist()
            self.spare[at] = self._take_slots(len(old), own=True)
            self.free += old
            self._upload()

    def _clear(self, slots: np.ndarray):
        """Take these slots out of use: free ones, or cached ones whose experts move or leave the cache."""
        gone = set(slots.tolist())
        self.free = [s for s in self.free if s not in gone]
        src = slots[self.used_at[slots] != self.NEVER]
        src = src[np.argsort(-self.used_at[src], kind="stable")]        # the most recently used first
        n_free = min(len(src), len(self.free))
        dst = [self.free.pop() for _ in range(n_free)]
        at = self.used_at.copy()
        at[slots] = self.NEVER
        m = len(src) - n_free
        if m:
            old = np.argpartition(at, m)[:m]
            old = old[np.argsort(at[old], kind="stable")]
            old = old[at[old] < self.used_at[src[n_free:]]]             # (a rising against a falling sequence)
            self._drop(old)
            dst += old.tolist()
        move, dst = src[: len(dst)], np.array(dst, np.int64)
        keys, used = self.key_at[move], self.used_at[move]
        self._drop(src)
        if len(move):
            self._move(move, dst)
            self.slot_of.reshape(-1)[keys] = dst
            self.key_at[dst], self.used_at[dst] = keys, used
        self._upload()

    def _move(self, src, dst):
        """Copy experts between slots, on the compute stream: after the kernels that read either."""
        a, b = [], []
        for k, t in self.pool.items():
            n = self.slot_bytes(k)
            a += [Buffer.from_handle(t.ptr + s * n, n) for s in src.tolist()]
            b += [Buffer.from_handle(t.ptr + s * n, n) for s in dst.tolist()]
        copy_batch(dev.stream(), a, b)

    def _zero(self, s: int):
        for t, (a, b) in zip(self.pool.values(), self.shapes.values()):
            t[s * a : (s + 1) * a].zero_()

    def _upload(self):
        self.slot_dev.copy_from_host(self.slot_of, sync=False)   # staged: the host copy may change after
        self.spare_dev.copy_from_host(self.spare, sync=False)

    def _apply_done(self, wait=False) -> bool:
        changed, left = False, []
        for ev, keys, slots in self.pending:
            if wait or ev.is_done:
                if wait:
                    ev.sync()
                self._enter(keys, slots)
                self.inflight[keys] = False
                changed = True
            else:
                left.append((ev, keys, slots))
        self.pending = left
        return changed

    # ---- prefill
    # A prefill step reads each layer's routing on the host, so it knows the layer's missing experts before
    # their GEMMs. They are copied once each on the copy stream (faster than the GEMMs' own reads of host
    # memory, and once per expert instead of once per row tile) while the GEMMs of the cached experts run.
    # PCIe would still be idle during the rest of the layer, so the next layer's misses are copied ahead as
    # far as they can be guessed: its uncached experts that recent chunks used most.
    #
    # The copies go to a ring of slots borrowed from the LRU's cold end for the step. A layer's slots return
    # to the ring when the next layer's routing has been read (a sync, so no kernel reads them any more);
    # only experts that many of the step's tokens chose stay cached, as the decode after it will want them.
    # Keeping every missing expert thrashed the LRU: a long chunk sweeps nearly all experts of all layers,
    # and the decode's hot experts went with them.
    COPY_MIN_TILES = 4      # row tiles from which an expert stays cached,
    KEEP_SHARE = 0.05       # or the share of the step's tokens that chose it (decode after a 512-token
                            # prompt: 84 tok/s without this rule, 100 with it)
    RING_SLOTS = 256
    COPY_GROUP = 32         # missing experts copied, then computed, at a time
    # Experts prefetched per layer: one per TOKENS_PER_AHEAD tokens, at most MAX_AHEAD. A wrong guess delays
    # the copies that are needed, and few tokens use few experts: of the top 32, 92% are used at 512 tokens
    # and 66% at 128 (replayed routing, mixed topics). 64 at 1024 tokens: 0.65 s to the first token, 32: 0.52.
    TOKENS_PER_AHEAD = 16
    MAX_AHEAD = 32
    USAGE_DECAY = 0.9
    # Between two layers of a prefill step, decode steps of other sequences may run (Qwen4Model.step). The table is that of
    # the layer before, whose experts are in place. An expert copied ahead for a later layer is not in the table yet: if the
    # decode step uses it, its GEMMs store it a second time, and ensure() gives the ring's slot back.

    def begin_prefill(self, n_tokens: int, first: int = 0, last: int | None = None):
        """Before a step whose layers first .. last (default: every main layer) call ensure(): borrow the
        ring, and start prefetching the first layers (the step's host lookups come next)."""
        ring = min(self.RING_SLOTS, self.num_slots // 4)
        self.prefilling = True
        self.last_layer = self.main_layers - 1 if last is None else last
        self.ahead = min(n_tokens // self.TOKENS_PER_AHEAD, self.MAX_AHEAD, ring // 2)
        self.n_tokens = n_tokens
        self.usage_weight = min(1.0, 200 / n_tokens)   # being used by a long chunk says less
        self.popular *= self.POPULAR_DECAY
        self._apply_done(wait=bool(self.pending))
        self.ring = self._take_slots(ring).tolist()
        self._upload()                                 # the victims leave the table ...
        self.copy_stream.wait(dev.stream().record())   # ... after every kernel that may still read them
        i = first
        while i <= self.last_layer and self.prefetch(i) and len(self.ring) >= ring // 2 + self.ahead:
            i += 1

    def prefetch(self, i: int) -> bool:
        """Start copying layer i's most used uncached experts into the ring, unless that was done. Its
        table row changes only in ensure(i)."""
        if i > self.last_layer or i in self.staged:
            return False
        want = np.nonzero(self.slot_of[i] < 0)[0]
        want = want[np.argsort(-self.usage[i, want], kind="stable")][: min(self.ahead, len(self.ring))]
        if len(want) == 0:
            return False
        slots = {e: self.ring.pop() for e in want.tolist()}
        self._copy(i * self.E + want, list(slots.values()), self.copy_stream)
        self.staged[i] = (self.copy_stream.record(), slots)
        return True

    def ensure(self, i: int, experts: np.ndarray, tiles: np.ndarray, rows: np.ndarray) -> list:
        """Layer i's routing has been read: `experts` (unique ids) with `tiles` row tiles, `rows` tokens each. Gives every
        expert a slot (as far as the ring goes; the GEMMs read the rest from host memory) and returns
        them in groups to compute in this order, [(indices into experts, group)]; ready(group) goes
        before each group's GEMMs."""
        self._apply_done(wait=bool(self.pending))
        for l in [l for l in self.staged if l < i]:     # no kernel reads these any more
            for e, s in self.staged.pop(l)[1].items():
                self.slot_of[l, e] = -1
                self.ring.append(s)
        ev, staged = self.staged.setdefault(i, (None, {}))
        self.ring += [staged.pop(e) for e in list(staged) if self.slot_of[i, e] >= 0]      # (stored by a decode step)
        used = np.zeros(self.E, np.float32)
        used[experts] = self.usage_weight
        self.usage[i] = self.USAGE_DECAY * self.usage[i] + used
        need = i * self.E + experts
        self.popular[need] += self.usage_weight
        s = self.slot_of[i, experts]
        hit = s >= 0
        self.clock += 1
        self.used_at[s[hit]] = self.clock
        cached, ahead, missing, host = np.nonzero(hit)[0].tolist(), [], [], []
        self.hits += len(cached)
        self.misses += len(experts) - len(cached)      # a prefetched expert crossed PCIe too
        for j in np.nonzero(~hit)[0].tolist():
            (ahead if int(experts[j]) in staged else missing).append(j)
        missing.sort(key=lambda j: -tiles[j])  # if the ring runs out: the fewest reads from host memory
        n = len(self.ring)
        missing, host = missing[:n], missing[n:]
        for j in missing:
            e = int(experts[j])
            staged[e] = self.uncopied[(i, e)] = self.ring.pop()
        for e, s in staged.items():
            self.slot_of[i, e] = s
        keep = (tiles >= self.COPY_MIN_TILES) | (rows >= self.KEEP_SHARE * self.n_tokens)
        stay = [e for e, k in zip(experts.tolist(), keep) if k and e in staged]
        if stay:                             # these stay cached: the ring gets other slots
            self._enter(i * self.E + np.array(stay), [staged.pop(e) for e in stay])
            self.ring += self._take_slots(len(stay), keep=need).tolist()
        self._upload()
        G = self.COPY_GROUP
        groups = [(cached, None), (ahead, ev)]
        groups += [(g, [(i, int(experts[j])) for j in g]) for g in (missing[k : k + G] for k in range(0, len(missing), G))]
        return [g for g in groups + [(host, None)] if g[0]]

    def ready(self, group):
        """Make the compute stream wait until a group's experts are in their slots (starts the copies of
        missing ones). group: None, the event of copies already started, or [(layer, expert)] to copy."""
        if isinstance(group, list):
            self._copy([i * self.E + e for i, e in group], [self.uncopied.pop(key) for key in group], self.copy_stream)
            group = self.copy_stream.record()
        if group is not None:
            dev.stream().wait(group)

    def settle(self, i: int):
        """After layer i's GEMMs, before other kernels that may read any expert of the table: also those copied ahead for
        layer i that it did not use, and so did not wait for."""
        ev = self.staged[i][0]
        if ev is not None:
            dev.stream().wait(ev)

    def end_prefill(self):
        """After the step (also a failed one): the ring's slots go back to the cache, the experts still
        in it as its first victims."""
        for (i, e), s in self.uncopied.items():        # a failed step: these slots hold something else
            self.slot_of[i, e] = -1
            self.used_at[s] = self.NEVER
            self.staged[i][1].pop(e, None)
            self.free.append(s)
        for i, (ev, slots) in self.staged.items():
            self.ring += [slots.pop(e) for e in list(slots) if self.slot_of[i, e] not in (-1, slots[e])]
            self._enter(i * self.E + np.array(list(slots), np.int64), list(slots.values()), first_out=True)
        dev.stream().wait(self.copy_stream.record())   # copies no GEMM waited for (a failed step)
        self.free += self.ring
        self.ring, self.staged, self.uncopied = [], {}, {}
        self.prefilling, self.to_fill = False, self.FILL
        self._upload()

    # ---- asynchronous path (decode)
    def finish_step(self, n_tokens: int, n_seqs: int):
        """After a step whose MoE layers wrote their routing to routes_dev: read it back (async)."""
        Buffer.from_handle(self.routes_dev.ptr, self.routes_dev.nbytes).copy_to(
            Buffer.from_handle(self.routes_host.ctypes.data, self.routes_host.nbytes), stream=dev.stream())
        Buffer.from_handle(self.fill_dev.ptr, self.fill_dev.nbytes).copy_to(
            Buffer.from_handle(self.fill_host.ctypes.data, self.fill_host.nbytes), stream=dev.stream())
        self.routes_event = dev.stream().record()
        self.routes_n, self.routes_seqs = n_tokens, n_seqs
        self.to_fill = self.FILL

    def _admit(self, missed: np.ndarray) -> np.ndarray:
        """Which of a decode step's missed experts to copy in.

        A missed expert has crossed PCIe already (the GEMMs read it from host memory), so copying it in pays
        off only if it is used again before it is evicted. With several requests most are not, and the
        copies slow down the next step's reads: there an expert is copied in at its second miss within
        ADMIT_WINDOW steps. RTX 5060 Ti, new prompts from mixed topics, all misses -> filtered (window 8;
        4 was 2-4% faster still with 8 and 16 requests): 4 requests 117 -> 136 tok/s, 8: 135 -> 164,
        16: 145 -> 173. One or two requests gain nothing: they miss little and reuse more."""
        self.step += 1
        new = missed[~self.inflight[missed]]
        if self.routes_seqs >= self.FILTER_SEQS:
            new = new[self.step - self.last_miss[new] <= self.ADMIT_WINDOW]
        self.last_miss[missed] = self.step
        # (not more than two steps' copies under way, also if PCIe is slow: see _least)
        most = min(self.MAX_ADMIT, 2 * self.MAX_ADMIT - np.count_nonzero(self.inflight))
        if len(new) > most:      # from all layers
            new = new[np.linspace(0, len(new) - 1, most).astype(int)]
        return new

    def maintain(self):
        """After a decode step's logits were read, or before the next step: count its hits and misses, enter
        finished copies and the experts its GEMMs stored in spare slots, and start copying the other missed
        experts in (not in the middle of a prefill step, whose own copies go first). With MTP the engine calls it while the
        device drafts, which hides its time."""
        changed = False
        if self.routes_event is not None:
            self.routes_event.sync()   # done already: the engine read that step's logits
            self.routes_event = None
            table = self.slot_of.reshape(-1)
            used = np.zeros(self.L * self.E, bool)
            used[self.routes_host[:, : self.routes_n * self.K] + np.arange(self.L)[:, None] * self.E] = True
            used = np.nonzero(used)[0]
            self.popular[used] += 1 / 40            # (an answer of 40 tokens counts as much as the prompt)
            slots = table[used]
            hit = slots >= 0
            self.clock += 1
            at = slots[hit]
            self.used_at[at[self.used_at[at] != self.NEVER]] = self.clock      # (not of the ring's)
            missed = used[~hit]
            self.hits += len(used) - len(missed)
            self.misses += len(missed)
            i, r = np.nonzero(self.fill_host[: self.main_layers] >= 0)
            filled = i * self.E + self.fill_host[i, r]
            changed = self._apply_done()
            if len(filled):
                got = self.spare[i, r].astype(np.int64)
                self.spare[i, r] = self._take_slots(len(filled), keep=used)
                new = ~self.inflight[filled] & (table[filled] < 0)    # not: an older miss's copy, keep that one
                self.free += got[~new].tolist()
                self._enter(filled[new], got[new])
                changed = True
            # not cached by now: neither filled, nor by a copy that has just finished
            admit = self._admit(missed[table[missed] < 0])
            if len(admit) and not self.prefilling:
                slots = self._take_slots(len(admit), keep=used)
                self._upload()                 # the victims leave the table first ...
                self.copy_stream.wait(dev.stream().record())   # ... after every kernel that may still read them
                self._copy(admit, slots, self.copy_stream)
                self.inflight[admit] = True
                self.pending.append((self.copy_stream.record(), admit, slots))
                changed = False
        else:
            changed = self._apply_done()
        if changed:
            self._upload()

    # ---- while nothing runs
    # The experts of the last request are cached, and those that the next prompt needs may be others. In a replay of 70
    # chats about mixed topics, this left 128 instead of 224 misses in the first step of prompts of up to 200 tokens with
    # 7,600 slots, and no more than before in the steps after it. (With 5,400 slots and no limit on the copies there were
    # more in those: 54 instead of 48.)
    FILL = 256              # experts copied in at most from one step to the next (35 ms)
    FILL_GAIN = 2           # how much more popular than the one it replaces
    POPULAR_DECAY = 0.993   # per prefill step

    def fill(self, n: int = 32) -> bool:
        """Copy up to n of the most popular experts in that are not cached: to free slots, or in the place of the least
        popular ones. Waits for the copies (4 ms). False if there is nothing left to do."""
        self.maintain()
        if self._apply_done(wait=bool(self.pending)):
            self._upload()
        n = min(n, self.to_fill)
        new = np.nonzero(self.slot_of.reshape(-1) < 0)[0]
        new = new[np.argsort(-self.popular[new], kind="stable")][:n]
        new = new[self.popular[new] > 0]
        slots = [self.free.pop() for _ in range(min(len(new), len(self.free)))]
        old = np.nonzero(self.used_at != self.NEVER)[0]
        old = old[np.argsort(self.popular[self.key_at[old]], kind="stable")][: len(new) - len(slots)]
        rest = new[len(slots) : len(slots) + len(old)]
        old = old[self.popular[rest] > self.FILL_GAIN * self.popular[self.key_at[old]]]
        new, slots = new[: len(slots) + len(old)], np.array(slots + old.tolist(), np.int64)
        self.to_fill = self.to_fill - len(new) if len(new) == n else 0
        if len(new) == 0:
            return False
        self._drop(old)
        self._upload()                                 # the victims leave the table first ...
        self.copy_stream.wait(dev.stream().record())   # ... after every kernel that may still read them
        self._copy(new, slots, self.copy_stream)
        self.copy_stream.record().sync()
        self._enter(new, slots)
        self._upload()
        return True


# --------------------------------------------------------------------- weights

class Weights:
    def __init__(self, cfg: Qwen4Config, model_dir, weight_dtype: str = "int8", keep_bf16=(), int4=(),
                 load_mtp: bool = False, output_ids=None, ngram_dtype: str = "bf16"):
        """output_ids: tokens whose rows the LM head has (default: all). weight_dtype: dense layers in int8 (weight-only, bf16 activations), "w8a8" (int8, and int8
        activations in prefill steps, gemm.A8_ROWS, and for the experts' gate and up in decode) or bf16. Routers, norms and the PLE projections
        stay bf16."""
        assert weight_dtype in ("bf16", "int8", "w8a8"), weight_dtype
        assert ngram_dtype in ("bf16", "int4"), ngram_dtype
        st = self.st = SafetensorsDir(model_dir)
        keep_bf16 = set(keep_bf16) | set(filter(None, os.environ.get("SERVE_QWEN4_KEEP_BF16", "").split(",")))
        a8 = weight_dtype == "w8a8"
        q8 = (lambda w: QWeight.quantize(w, a8)) if weight_dtype != "bf16" else (lambda w: w)

        # int4: groups in int4 (MSE scales, like the experts) instead of int8
        int4 = set(int4) | set(filter(None, os.environ.get("SERVE_QWEN4_DENSE_INT4", "").split(",")))
        self.int4_groups = int4

        def quant_for(group):   # keep_bf16: groups (hc, attn, gdn, shared, head) left in bf16
            if group in keep_bf16:
                return lambda w: w
            return Q.quantize_w4_mse if group in int4 else q8

        def raw(name):   # the MTP's tensors are top-level ("mtp."), the rest under PREFIX
            return st.get(name if name.startswith("mtp.") else PREFIX + name)

        def up(name):
            return DT.from_numpy(np.ascontiguousarray(raw(name)), "bf16")

        def cat(names, rows=None):
            a = np.concatenate([raw(n).reshape(-1, raw(n).shape[-1]) for n in names], axis=0)
            if rows is not None and rows > a.shape[0]:
                a = np.concatenate([a, np.zeros((rows - a.shape[0], a.shape[1]), a.dtype)])
            return DT.from_numpy(np.ascontiguousarray(a), "bf16")

        def hc(p, combine=True):
            names = [p + "input_mix_weight_down.weight"] + ([p + "block_inject_weight.weight"] if combine else [])
            qh = quant_for("hc")
            hcw = {"norm": up(p + "hc_norm.weight"), "dc": qh(cat(names, DC if combine else None)),
                   "up": qh(up(p + "input_mix_weight_up.weight"))}
            if isinstance(hcw["up"], QWeight):
                hcw["up"].a8 = False    # its int8 activations caused 4/5 of the KL divergence of all layers'
            return hcw

        H = cfg.hidden_size
        self.rows = RowReader()
        self.embed = raw("embed_tokens.weight")              # host memmap [vocab, H]
        head = st.get("lm_head.weight")
        head = head if output_ids is None else head[output_ids]
        self.lm_head = quant_for("head")(DT.from_numpy(np.ascontiguousarray(head), "bf16"))
        self.mixer = hc("hyper_connection_mixer.", combine=False)
        def block(p, kind):
            L = {"kind": kind, "attn_hc": hc(p + "attn_hyper_connection."),
                 "mlp_hc": hc(p + "mlp_hyper_connection."),
                 "router": cat([p + "mlp.gate.weight", p + "mlp.shared_expert_gate.weight"], DC),
                 "sh_gate_up": quant_for("shared")(cat([p + "mlp.shared_expert.gate_proj.weight",
                                          p + "mlp.shared_expert.up_proj.weight"])),
                 "sh_down": quant_for("shared")(up(p + "mlp.shared_expert.down_proj.weight"))}
            if kind == "full_attention":
                a = p + "self_attn."
                qa = quant_for("attn")
                L.update(qkv=qa(cat([a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"])),
                         o=qa(up(a + "o_proj.weight")), q_norm=up(a + "q_norm.weight"),
                         k_norm=up(a + "k_norm.weight"), idx_qk=qa(up(a + "indexer.index_qk_proj.weight")),
                         idx_qn=up(a + "indexer.q_layernorm.weight"),
                         idx_kn=up(a + "indexer.k_layernorm.weight"))
            else:
                a = p + "linear_attn."
                L["in"] = quant_for("gdn")(cat([a + "in_proj_qkv.weight", a + "in_proj_z.weight",
                                     a + "in_proj_b.weight", a + "in_proj_a.weight"]))
                conv = raw(a + "conv1d.weight")[:, 0, :]  # [C, K]
                L["conv_wt"] = DT.from_numpy(np.ascontiguousarray(conv.T), "bf16")
                L["A_log"] = up(a + "A_log")
                L["dt_bias"] = up(a + "dt_bias")
                L["norm"] = up(a + "norm.weight")
                L["out"] = quant_for("gdn")(up(a + "out_proj.weight"))
            return L

        self.layers = []
        for i, kind in enumerate(cfg.layer_types):
            p = f"layers.{i}."
            L = block(p, kind)
            if i in cfg.ple_layers:
                L["ple"] = self._ple(cfg, st, p + "ple.", raw, up, self.rows, model_dir if ngram_dtype == "int4" else None)
            self.layers.append(L)
        self.mtp = None
        if load_mtp:
            # the MTP layer (an attention layer with its own 256 experts, all int4 on the GPU) and
            # its inputs: the main model's final streams and the next token's embedding (see mtp_step)
            m = self.mtp = block("mtp.layers.0.", "full_attention")
            m.update(pre_e=up("mtp.pre_fc_norm_embedding.weight"), pre_h=up("mtp.pre_fc_norm_hidden.weight"),
                     fc_e=q8(up("mtp.fc_embedding.weight")), fc_h=q8(up("mtp.fc_hidden.weight")),
                     mixer=hc("mtp.hyper_connection_mixer.", combine=False))
            if a8:
                m["fc_h"].a8 = False     # 4 rows per token: more than A8_ROWS in decode as well
        dev.sync()

    @staticmethod
    def _ple(cfg, st, p, raw, up, rows, pack_from=None):
        """pack_from: the model's directory, to read the n-gram rows from the int4 copy of its table."""
        # dilated causal conv (kernel K, dilation ngram_size) as a plain one with zero taps between
        K, dil = cfg.ple_conv_kernel_size, cfg.ngram_size
        w = raw(p + "conv1d.weight")[:, 0, :]  # [C, K] bf16 bits
        wt = np.zeros(((K - 1) * dil + 1, w.shape[0]), np.uint16)
        wt[::dil] = w.T
        e = p + "ple_embedding."
        names = [f"{PREFIX}{e}ngram_embedding.shard_{k}.weight" for k in range(cfg.split_ngram_parts)]
        if pack_from is None:
            tables = [rows.table(st, n) for n in names]
        else:
            fd, n = rows.open(ngram_table.build(pack_from, st, names)), st.shape(names[0])[0]
            tables = [(fd, k * n * ngram_table.ROW_BYTES, ngram_table.ROW_BYTES, n) for k in range(len(names))]
        return {"key": up(p + "key_proj.weight"), "value": up(p + "value_proj.weight"),
                "norm_key": up(p + "norm_key.weight"), "norm_query": up(p + "norm_query.weight"),
                "norm_conv": up(p + "norm_conv.weight"), "conv_wt": DT.from_numpy(wt, "bf16"),
                "mult": raw(e + "layer_multipliers").astype(np.int64),
                "sizes": raw(e + "ngram_heads_vocab_sizes").astype(np.int64),
                "offs": raw(e + "ngram_heads_offsets").astype(np.int64),
                "shards": [raw(f"{e}ngram_embedding.shard_{k}.weight") for k in range(cfg.split_ngram_parts)],
                "tables": tables, "packed": pack_from is not None}


class RowReader:
    """Random rows of tables in checkpoint files that don't fit in RAM (the 41 GB n-gram table).

    Through the memmap every row was a page fault served one after another, each also reading ahead
    128 KB for a 256-byte row. Here the file says no readahead (POSIX_FADV_RANDOM), and the kernel is
    asked for all rows at once (POSIX_FADV_WILLNEED, which does not wait) before they are read one by
    one. That beats 32 threads calling pread at every size, and does not make the engine's thread
    compete for the GIL: 16 rows 0.5 ms from the disk / 0.1 from the page cache (threads: 1.6 / 0.8),
    32768 rows 480 / 42 ms (642 / 473)."""

    def __init__(self):
        self.fds = {}

    def table(self, st: SafetensorsDir, name: str):
        """(fd, data offset, row bytes, rows) of a 2-D tensor."""
        path, off = st.location(name)
        rows, width = st.shape(name)
        return self.open(path), off, width * 2, rows   # bf16

    def open(self, path) -> int:
        if path not in self.fds:
            fd = os.open(path, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
            self.fds[path] = fd
        return self.fds[path]

    def read(self, jobs: list, out: np.ndarray):
        """jobs: [(table, row indices, output rows)]; out: [n, row bytes] uint8."""
        work = [(fd, off + int(r) * rb, rb, int(o)) for (fd, off, rb, _), rows, outs in jobs
                for r, o in zip(rows, outs)]
        for fd, pos, n, _ in work:
            os.posix_fadvise(fd, pos, n, os.POSIX_FADV_WILLNEED)
        for fd, pos, n, o in work:
            got = os.preadv(fd, [out[o]], pos)
            assert got == n, (got, n)


# --------------------------------------------------------------------- cache

KV_STORAGE = {"bf16": "bf16", "fp8": "u8", "nvfp4": "i8"}     # array dtypes (see kernels/attention.py)
KV_BYTES = {"bf16": lambda n: 2 * n, "fp8": lambda n: n, "nvfp4": lambda n: n * 9 // 16}     # of n values


class HostTier:
    """KV blocks in pinned host memory, for contexts that do not fit on the GPU: fp8 keys and values and the
    indexer's raw keys (NVFP4 instead of fp8 if the blocks on the GPU are). Its group keys stay on the GPU
    (Qwen4Cache.ig has all blocks), as every token is scored against all of them.

    Kernels write the blocks and decode attention reads them in place, over PCIe: 2,048 selected keys per layer,
    0.3 ms. Prefill attention reads a block for many queries, so each layer's blocks are first copied to the same
    places of a staging buffer on the GPU (`stage`), which holds one layer."""
    MERGE = 4        # blocks not needed that are copied along rather than starting another copy
    HOST_FREE = 1.5 * 2**30      # host memory to leave available

    def __init__(self, cache: "Qwen4Cache", cfg: Qwen4Config, blocks: int, mtp: bool, kv_dtype: str = "bf16"):
        self.first, self.blocks = cache.num_blocks, blocks
        arrays = [a for a in Qwen4Cache._block_arrays(cfg, cache.block_size, mtp, self.dtype(kv_dtype)) if a[0] != "ig"]
        need = blocks * sum(math.prod(shape) * DTYPES[dt][0] for _, _, shape, dt in arrays)
        free = dev.available_ram()
        if need > free - self.HOST_FREE:
            raise MemoryError(f"the KV cache's host part needs {need / 1e9:.1f} GB of RAM for {blocks * cache.block_size} "
                              f"tokens, and {max(0, free - self.HOST_FREE) / 1e9:.1f} GB can be used: lower "
                              "--max-model-len")
        self.k, self.v, self.ik, self._bufs = {}, {}, {}, []
        for name, i, shape, dtype in arrays:
            buf, arr, view = pinned((blocks,) + shape, DTYPES[dtype][2], dtype)
            arr[:] = 0       # (positions the MTP skipped are read)
            self._bufs.append(buf)
            getattr(self, name)[i] = view
        shape, dtype = next(iter(self.k.values())).shape, next(iter(self.k.values())).dtype
        self.staging = DT.empty(shape, dtype), DT.empty(shape, dtype)
        log.info("KV cache in host memory: %d tokens, %.2f GB (%d blocks of %d)", blocks * cache.block_size,
                 need / 1e9, blocks, cache.block_size)

    @staticmethod
    def dtype(kv_dtype: str) -> str:
        """The tier's KV format for that of the blocks on the GPU."""
        return "nvfp4" if kv_dtype == "nvfp4" else "fp8"

    @staticmethod
    def gpu_bytes(cfg: Qwen4Config, block_size: int, mtp: bool, blocks: int, kv_dtype: str = "bf16") -> int:
        """What the tier takes on the GPU: group keys and the staging buffer."""
        size = {}
        for name, _, shape, dt in Qwen4Cache._block_arrays(cfg, block_size, mtp, HostTier.dtype(kv_dtype)):
            size.setdefault(name, []).append(math.prod(shape) * DTYPES[dt][0])
        return blocks * (sum(size["ig"]) + size["k"][0] + size["v"][0])

    def runs(self, blocks) -> list[tuple[int, int]]:
        """[start, end) ranges of the tier's blocks among `blocks` (cache block ids)."""
        out = []
        for b in sorted(b - self.first for b in blocks if b >= self.first):
            if out and b - out[-1][1] <= self.MERGE:
                out[-1][1] = b + 1
            else:
                out.append([b, b + 1])
        return [tuple(r) for r in out]

    def stage(self, i, runs):
        """Layer i's blocks to the staging buffer, after the kernels launched before (they may write them)."""
        for src, dst in zip((self.k[i], self.v[i]), self.staging):
            n = src.nbytes // self.blocks
            for a, b in runs:
                Buffer.from_handle(dst.ptr + a * n, (b - a) * n).copy_from(
                    Buffer.from_handle(src.ptr + a * n, (b - a) * n), stream=dev.stream())
        return self.staging


class Qwen4Cache:
    """Paged KV for the attention layers; per slot: DeltaNet conv + recurrent state, PLE conv state."""

    def __init__(self, cfg: Qwen4Config, num_slots: int, num_blocks: int, block_size: int = 64, mtp: bool = False,
                 ssm_dtype: str = "bf16", kv_dtype: str = "bf16", experts: ExpertStore | None = None,
                 host_blocks: int = 0, states_in: ExpertStore | None = None):
        """host_blocks: blocks num_blocks .. num_blocks + host_blocks - 1 are in host memory (HostTier).
        experts: put the blocks into this store's shared slots (one each, see shared_layout); the blocks may
        be used while they are not lent to it. states_in: the same for the recurrent states (see state_layout)."""
        self.num_slots, self.num_blocks, self.block_size = num_slots, num_blocks, block_size
        Hkv, D = cfg.num_key_value_heads, cfg.head_dim
        self.k, self.v, self.conv, self.ssm, self.ple_conv = {}, {}, {}, {}, {}
        self.ik, self.ig = {}, {}   # indexer: raw keys per position, normed + rotated key per group
        self.ple_ids = {}   # (layer, slot) -> last ngram_size - 1 tokens (host)
        self.ngram_ctx, self.eos = cfg.ngram_size - 1, cfg.eos_token_id
        place = {}
        if experts is not None:
            assert num_blocks <= experts.shared
            place, _ = self.shared_layout(cfg, block_size, mtp, kv_dtype)
            for s in range(experts.first_shared, experts.num_slots):
                experts._zero(s)
        for name, i, shape, dtype in self._block_arrays(cfg, block_size, mtp, kv_dtype):
            if (name, i) in place:
                region, off = place[name, i]
                pool, stride = experts.pool[region], experts.slot_bytes(region)
                t = DT(pool.buf, pool.ptr + experts.first_shared * stride + off, (num_blocks,) + shape,
                       (stride // DTYPES[dtype][0],) + _contig_strides(shape), dtype)
            else:
                t = DT.zeros((num_blocks + (host_blocks if name == "ig" else 0),) + shape, dtype)
            getattr(self, name)[i] = t
        self.experts = experts
        self.host = HostTier(self, cfg, host_blocks, mtp, kv_dtype) if host_blocks else None
        Hv, Dk, Dv = cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim
        for i in cfg.linear_layers:
            self.conv[i] = DT.zeros((num_slots, cfg.linear_conv_kernel_dim - 1, cfg.linear_conv_dim), "bf16")
            if states_in is None:
                self.ssm[i] = DT.zeros((num_slots, Hv, Dk, Dv), ssm_dtype)
        if states_in is not None:
            x = states_in
            place, per = self.state_layout(cfg, ssm_dtype)
            assert per == x.per_state and x.first_state + num_slots * per == x.first_work
            for s in range(x.first_state, x.first_work):
                x._zero(s)
            shape = (Hv, Dk, Dv)
            for i, (region, s) in place.items():
                pool, n = x.pool[region], x.slot_bytes(region)
                self.ssm[i] = DT(pool.buf, pool.ptr + (x.first_state + s) * n, (num_slots,) + shape,
                                 (per * n // DTYPES[ssm_dtype][0],) + _contig_strides(shape), ssm_dtype)
        for i in cfg.ple_layers:
            self.ple_conv[i] = DT.zeros((num_slots, Qwen4Cache._ple_state_rows(cfg), cfg.hc_count * cfg.hidden_size),
                                        "bf16")

    @staticmethod
    def _block_arrays(cfg: Qwen4Config, block_size: int, mtp: bool, kv_dtype: str) -> list:
        """What a KV block consists of: (attribute, layer, shape per block, dtype)."""
        width = KV_BYTES[kv_dtype](cfg.head_dim) // DTYPES[KV_STORAGE[kv_dtype]][0]
        kv = (cfg.num_key_value_heads, block_size, width), KV_STORAGE[kv_dtype]
        idx = lambda rows: ((rows, cfg.indexer_head_dim), "bf16")
        return [(name, i, *a) for i in list(cfg.full_layers) + (["mtp"] if mtp else [])
                for name, a in (("k", kv), ("v", kv), ("ik", idx(block_size)),
                                ("ig", idx(block_size // cfg.indexer_group)))]

    @staticmethod
    def shared_layout(cfg: Qwen4Config, block_size: int, mtp: bool = False, kv_dtype: str = "bf16"):
        """Where a KV block's arrays go in an expert slot, whose parts lie in four pools: {(attribute, layer):
        (pool, byte offset)}, and the bytes per block that do not fit (they get memory of their own). With bf16 KV,
        64 tokens per block and the MTP, only the group keys (45 KB) are left over and the slot is full to the
        byte. None if a block would fill less than 90% of a slot (fp8 KV: half)."""
        left = {k: a * b if k.endswith("_p") else a // 2 * b * 4 for k, (a, b) in expert_shapes(cfg).items()}
        size, used, place, rest = dict(left), 0, {}, 0
        arrays = [(math.prod(shape) * DTYPES[dt][0], name, i)
                  for name, i, shape, dt in Qwen4Cache._block_arrays(cfg, block_size, mtp, kv_dtype)]
        for n, name, i in sorted(arrays, key=lambda a: -a[0]):
            pool = next((k for k in left if left[k] >= n), None)
            if pool is None:
                rest += n
                continue
            place[name, i] = pool, size[pool] - left[pool]
            left[pool] -= n
            used += n
        return (place, rest) if used >= 0.9 * sum(size.values()) else None

    @staticmethod
    def state_layout(cfg: Qwen4Config, ssm_dtype: str = "bf16"):
        """Where the recurrent states of a state slot go in expert slots next to each other: {layer: (pool, slot)}, and how
        many slots. A layer's matrix is as large as the weights of gate and up, and as those of down in two slots. So
        three layers take two slots, all but their scales (3%). None if the sizes differ (f32 states)."""
        size = cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim * DTYPES[ssm_dtype][0]
        shapes = expert_shapes(cfg)
        if not size == math.prod(shapes["gu_p"]) == 2 * math.prod(shapes["dn_p"]):
            return None
        place = {i: (("gu_p", j // 3 * 2 + j % 3) if j % 3 < 2 else ("dn_p", j // 3 * 2))
                 for j, i in enumerate(cfg.linear_layers)}
        return place, 2 * -(-len(place) // 3)

    def regions(self) -> list[tuple[int, int, int]]:
        """What the KV blocks on the GPU consist of: (address in block 0, bytes, bytes from one block to the next). With shared
        slots, those as a whole."""
        out = []
        if self.experts is not None:
            for k, t in self.experts.pool.items():
                n = self.experts.slot_bytes(k)
                out.append((t.ptr + self.experts.first_shared * n, n, n))
        for t in (t for d in (self.k, self.v, self.ik, self.ig) for t in d.values()):
            n, step = math.prod(t.shape[1:]) * t.itemsize, t.strides[0] * t.itemsize
            if not any(at <= t.ptr < at + m for at, m, _ in out):
                out.append((t.ptr, n, step))
        return out

    @staticmethod
    def _ple_state_rows(cfg):
        return (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size

    def load_host_state(self, slot: int, ids):
        """The n-gram context of a slot whose state came from a prefix snapshot of ids (its last
        ngram_size - 1 tokens, eos before the first token, as _ngram_ids starts a sequence)."""
        ctx = self.ngram_ctx
        hist = np.concatenate([np.full(ctx, self.eos, np.int64), np.asarray(ids, np.int64)])[-ctx:]
        for i in self.ple_conv:
            self.ple_ids[(i, slot)] = hist.copy()

    def copy_slot(self, src: int, dst: int):
        """Copy a slot's state on the GPU to another slot (0.1 ms)."""
        for d in (self.conv, self.ssm, self.ple_conv):
            for t in d.values():
                t[dst].copy_(t[src])

    def reset_slot(self, slot: int):
        for d in (self.conv, self.ssm, self.ple_conv):
            for i in d:
                d[i][slot].zero_()
        for key in [k for k in self.ple_ids if k[1] == slot]:
            del self.ple_ids[key]

    @staticmethod
    def bytes_per_slot(cfg: Qwen4Config, ssm_dtype: str = "bf16") -> int:
        conv = (cfg.linear_conv_kernel_dim - 1) * cfg.linear_conv_dim * 2
        ple = Qwen4Cache._ple_state_rows(cfg) * cfg.hc_count * cfg.hidden_size * 2
        return (Qwen4Cache.recurrent_bytes(cfg, ssm_dtype) + len(cfg.linear_layers) * conv + len(cfg.ple_layers) * ple)

    @staticmethod
    def recurrent_bytes(cfg: Qwen4Config, ssm_dtype: str = "bf16") -> int:
        """Of bytes_per_slot: what state_layout puts into expert slots."""
        return (len(cfg.linear_layers) * cfg.linear_num_value_heads * cfg.linear_key_head_dim * cfg.linear_value_head_dim
                * DTYPES[ssm_dtype][0])

    @staticmethod
    def bytes_per_backup(cfg: Qwen4Config) -> int:
        """What a verify step saves per draft (Qwen4Model._backups)."""
        conv = (cfg.linear_conv_kernel_dim - 1) * cfg.linear_conv_dim
        inputs = cfg.linear_conv_dim + 2 * cfg.linear_num_value_heads
        ple = Qwen4Cache._ple_state_rows(cfg) * cfg.hc_count * cfg.hidden_size
        return 2 * (len(cfg.linear_layers) * (conv + inputs) + len(cfg.ple_layers) * ple)

    @staticmethod
    def bytes_per_block(cfg: Qwen4Config, block_size: int, mtp: bool = False, kv_dtype: str = "bf16") -> int:
        kv = KV_BYTES[kv_dtype](2 * block_size * cfg.num_key_value_heads * cfg.head_dim)
        idx = (block_size + block_size // cfg.indexer_group) * cfg.indexer_head_dim * 2
        return (len(cfg.full_layers) + mtp) * (kv + idx)


# --------------------------------------------------------------------- model

class _DecodeGraph:
    """Input buffers of one captured decode step (see Qwen4Model._graph_step)."""

    def __init__(self, batch: ForwardBatch, emb: np.ndarray, ngram: dict):
        self.batch = copy.copy(batch)   # same counts, but arrays of its own
        self.batch.place(DT.empty(batch.arrays.shape, "i32"))
        T = batch.padded_tokens
        self.staging, self._bufs = {}, []
        self.emb = self._input("emb", (T, emb.shape[1]))
        self.ngram = {i: self._input(i, (T, a.shape[1])) for i, a in ngram.items()}
        self.graph = self.logits = self.hidden = self.context = None

    def _input(self, key, shape):
        buf, arr, _ = pinned(shape, np.uint16)
        arr[:] = 0
        self._bufs.append(buf)
        self.staging[key] = arr
        return DT.zeros(shape, "bf16")

    def feed(self, batch: ForwardBatch, emb: np.ndarray, ngram: dict):
        """Copy this step's arrays and host lookups into the input buffers (on the stream, before the graph)."""
        assert batch.layout == self.batch.layout
        self.batch.arrays.copy_(batch.arrays)
        n = len(emb)
        for key, rows, dst in [("emb", emb, self.emb)] + [(i, ngram[i], self.ngram[i]) for i in ngram]:
            st = self.staging[key]
            st[:n] = rows
            Buffer.from_handle(dst.ptr, dst.nbytes).copy_from(Buffer.from_handle(st.ctypes.data, st.nbytes),
                                                              stream=dev.stream())



class Qwen4Model:
    # Steps of at most this many tokens take the decode path: no wait for the routing (_moe), and a captured graph.
    decode_tokens = 16
    spec_max_batch = 8       # MTP while at most this many requests run: then a draft for each fits into such a step
    # With a small expert cache, the experts of the drafts push out those that the next tokens need. (requests, expert slots
    # from which on so many gain from drafts; from a replay of recorded routing)
    DRAFT_SLOTS = (8, 6500), (4, 5700), (2, 3700)
    # Captured decode graphs kept, by last use. Each takes 2.5 MB of GPU memory, which the driver keeps for
    # later graphs when one is closed. n requests need up to 17 - n of them; a new capture costs 35 ms.
    MAX_GRAPHS = 32
    A8_DECODE = True         # int8 activations for the experts' gate and up in decode too (False: to measure what they change)
    takes_reserve = True     # the engine passes the GPU memory to leave free (see __init__)
    draft = _context = None  # DFlash2 draft model, and what the last _body computed for it (StepResult.context)

    def __init__(self, model_dir, cfg: Qwen4Config | None = None, load_mtp: bool = False,
                 weight_dtype: str = "int8", reserve_bytes: int | None = None, shared_slots: int = 0,
                 work_bytes: int = 0, margin_bytes: int = 0, limit_bytes: int | None = None,
                 more_shared: tuple[int, int] = (0, 0), states: tuple[int, int] = (0, 0), output_ids=None, draft_dir=None,
                 ngram_dtype: str = "bf16"):
        """reserve_bytes: GPU memory to leave free for the KV cache, state slots and activations after
        the dense weights; the expert cache takes the rest. Default: SERVE_QWEN4_RESERVE_GB or 3 GiB.
        shared_slots: expert slots whose memory is also KV blocks (Qwen4Cache's experts=). more_shared: up to so many if the
        expert cache is large enough, and what each of them takes besides (ExpertStore.share); experts.shared says how many.
        states: state slots whose memory is also expert slots, and how many each (Qwen4Cache's states_in=).
        work_bytes: memory in the expert cache that prefill steps use for temporaries (see workspace).
        margin_bytes, limit_bytes: what of the GPU memory the process may use, reserve included (dev.free_memory).
        output_ids: the tokens that logits have columns for, in this order (default: all; see engine/output_vocab.py).
        draft_dir: of a DFlash2 draft model (model/dflash2.py).
        ngram_dtype: of the n-gram table: bf16, in the checkpoint, or int4, a copy (model/ngram_table.py)."""
        dev.init()
        self.cfg = c = cfg or Qwen4Config.from_model_dir(model_dir)
        t = time.perf_counter()
        self.w = Weights(c, model_dir, weight_dtype, load_mtp=load_mtp, output_ids=output_ids, ngram_dtype=ngram_dtype)
        if draft_dir is not None:
            self.draft = DFlash2(draft_dir, self.w.embed, c.hidden_size)
        self.a8 = weight_dtype == "w8a8"
        log.info("dense weights loaded in %.1f s", time.perf_counter() - t)
        self.experts = ExpertStore(c, model_dir, self.w.st, mtp=load_mtp)
        dev.trim()
        if reserve_bytes is None:
            reserve_bytes = int(float(os.environ.get("SERVE_QWEN4_RESERVE_GB", "3")) * 2**30)
        work = -(-work_bytes // self.experts.bytes_per_expert)
        room = dev.free_memory(margin_bytes, limit_bytes) - reserve_bytes
        slots, shared_slots = self.experts.share(room, shared_slots, work + states[0] * states[1], *more_shared)
        self.experts.allocate(slots, self.decode_tokens, shared=shared_slots, work=work, states=states)
        self._pairs = {}
        self.use_graphs = os.environ.get("SERVE_QWEN4_GRAPHS", "1") != "0"
        self._graphs, self._arena, self._graph_cache = {}, None, None
        self._readback = Readback()
        self._bak = None      # verify backups, shared by every step (see _backups)
        self._ple_hist, self._step_backups = {}, {}
        self._ahead = {}      # (layer, slot) -> (context + tokens, [(rows getter, first row, rows)]): see read_ahead
        self._ahead_pool = ThreadPoolExecutor(1, thread_name_prefix="ngram-ahead")
        self._ones = {}
        log.info("experts on the GPU: %d of %d (%.0f%%), %.2f GB", slots, self.experts.L *
                 c.num_experts, 100 * slots / (self.experts.L * c.num_experts),
                 slots * self.experts.bytes_per_expert / 1e9)
        self.load_seconds = time.perf_counter() - t
        inv_freq = 1.0 / (c.rope_theta ** (np.arange(0, c.rotary_dim, 2, dtype=np.float32) / c.rotary_dim))
        self.inv_freq = DT.from_numpy(inv_freq.astype(np.float32))
        self.max_context = self.context_limit(c)

    @staticmethod
    def context_limit(cfg: Qwen4Config) -> int:
        """Longest context served (the checkpoint's max_position_embeddings)."""
        return cfg.max_position_embeddings

    @staticmethod
    def context_workspace(cfg: Qwen4Config, max_model_len: int, max_tokens: int) -> int:
        """Bytes of a step's temporaries that grow with the context: the indexer's scores and mask."""
        groups = -(-max_model_len // cfg.indexer_group)
        mask, score = select_rows(groups)
        return groups * (4 * min(max_tokens, score) + min(max_tokens, mask))

    @staticmethod
    def host_tier_bytes(cfg: Qwen4Config, block_size: int, mtp: bool, blocks: int, kv_dtype: str = "bf16") -> int:
        return HostTier.gpu_bytes(cfg, block_size, mtp, blocks, kv_dtype)

    @property
    def _selects_from(self) -> int:
        """The first position whose query has more complete key groups than the indexer budget (the ones before it see
        every key)."""
        G = self.cfg.indexer_group
        return (self.cfg.indexer_budget // G + 1) * G - 1

    def _sparse(self, batch: ForwardBatch) -> bool:
        """Does any query of the step see a selection of the keys? (Else the selection is skipped.)"""
        return batch.max_pos >= self._selects_from

    def forward(self, batch: ForwardBatch, cache: Qwen4Cache, return_hidden: bool = False):
        res = self.step(batch, cache, collect=return_hidden)
        return (res.logits, self._collected) if return_hidden else res.logits

    # ---- host lookups
    def _host_rows(self, table_rows: np.ndarray, T: int) -> DT:
        a = np.zeros((T, table_rows.shape[1]), np.uint16)
        a[: len(table_rows)] = table_rows
        return DT.from_numpy(a, "bf16", sync=False)

    def _ngram_hists(self, i, batch: ForwardBatch, cache) -> list:
        """[(slot, its last ngram_size - 1 tokens + this step's tokens)] per sequence; each slot keeps
        its context on the host (eos before the first token)."""
        ctx = self.cfg.ngram_size - 1
        out, row = [], 0
        for slot, n in batch.host_seqs:
            prev = cache.ple_ids.get((i, slot))
            if prev is None:
                prev = np.full(ctx, self.cfg.eos_token_id, np.int64)
            hist = np.concatenate([prev, batch.host_tokens[row : row + n]])
            row += n
            cache.ple_ids[(i, slot)] = hist[-ctx:].copy()
            self._ple_hist[(i, slot)] = hist   # a verify step's rollback takes the context back
            out.append((slot, hist))
        return out

    def _ngram_ids(self, P, hist: np.ndarray) -> np.ndarray:
        """[tokens, heads] rows of the n-gram table for hist[ngram_size - 1:], as Qwen4Reference.ngram_ids.
        A token's rows depend only on it and the ngram_size - 1 tokens before it."""
        c = self.cfg
        ctx, eos = c.ngram_size - 1, c.eos_token_id
        pos = np.arange(len(hist))
        eos_pos = np.where(hist == eos, pos, -1)
        prev_eos = np.concatenate([[-1], np.maximum.accumulate(eos_pos)[:-1]])
        in_seg = pos - (prev_eos + 1)
        shifted = [np.where((in_seg >= s) & (pos - s >= 0), hist[np.maximum(pos - s, 0)], eos)
                   for s in range(c.ngram_size)]
        blocks = []
        with np.errstate(over="ignore"):
            for g in range(2, c.ngram_size + 1):
                a = (g - 2) * c.heads_per_ngram
                mixed = shifted[0] * P["mult"][0]
                for q in range(1, g):
                    mixed = np.bitwise_xor(mixed, shifted[q] * P["mult"][q])
                ids = np.remainder(mixed[:, None], P["sizes"][None, a : a + c.heads_per_ngram])
                blocks.append(ids + P["offs"][None, a : a + c.heads_per_ngram])
        return np.concatenate(blocks, axis=1)[ctx:]

    def _ngram_lookup(self, i, P, batch: ForwardBatch, cache) -> np.ndarray:
        """[num_tokens, heads * width] n-gram rows of the step: from read_ahead where its tokens are the
        ones that came, the rest read now. Then starts reading the prefills' next chunks
        (batch.host_next), while the GPU works on this step."""
        ctx = self.cfg.ngram_size - 1
        hists = self._ngram_hists(i, batch, cache)
        parts, ids = [], []   # per sequence: (read-ahead rows or None, tokens left to read)
        for slot, hist in hists:
            ahead, k = self._ahead.pop((i, slot), None), 0
            if ahead is not None:
                k = min(len(hist), len(ahead[0])) - ctx
                # compared by content, so a slot given to another request cannot get stale rows
                if not np.array_equal(hist[: ctx + k], ahead[0][: ctx + k]):
                    k = 0
            got, left = [], k
            for rows, row, n in ahead[1] if k else ():
                if left > 0:
                    got.append(rows()[row : row + min(n, left)])
                    left -= n
            parts.append((got, len(hist) - ctx - k))
            if len(hist) - ctx > k:
                ids.append(self._ngram_ids(P, hist[k:]))
        read = self._ngram_rows(P, np.concatenate(ids)) if ids else None
        self._read_ahead(i, P, cache, batch.host_next, background=True)
        out, row = [], 0
        for got, n in parts:
            out += got
            if n:
                out.append(read[row : row + n])
                row += n
        return np.concatenate(out) if len(out) > 1 else out[0]

    def read_ahead(self, cache, items: list):
        """Read the host rows of tokens the next step will probably hold, for when the GPU has work anyway.
        items: [(slot, tokens)], the tokens that follow those the slot has taken so far. Called again
        with more tokens (a draft for the token after the last), it reads only the new ones."""
        for i in self.cfg.ple_layers:
            self._read_ahead(i, self.w.layers[i]["ple"], cache, items)

    def _read_ahead(self, i, P, cache, items: list, background: bool = False):
        """background: on another thread (a prefill's next chunk). The few rows of a decode step are read
        here: a thread competing for the GIL cost the engine's more time than the read."""
        ctx = self.cfg.ngram_size - 1
        new, row = [], 0      # one read for all slots
        for slot, toks in items:
            hist = np.concatenate([cache.ple_ids[(i, slot)], np.asarray(toks, np.int64)])
            old, segs = self._ahead.get((i, slot), (hist[:ctx], []))
            if len(old) > len(hist) or not np.array_equal(old, hist[: len(old)]):
                old, segs = hist[:ctx], []
            n = len(hist) - len(old)
            if n:
                new.append((slot, hist, segs, row, n))
                row += n
        if not new:
            return
        tails = [hist[len(hist) - n - ctx :] for _, hist, _, _, n in new]
        read = lambda: self._ngram_rows(P, np.concatenate([self._ngram_ids(P, h) for h in tails]))
        if background:
            rows = self._ahead_pool.submit(read).result
        else:
            got = read()
            rows = lambda: got
        for slot, hist, segs, row, n in new:
            self._ahead[(i, slot)] = (hist, segs + [(rows, row, n)])

    def _ngram_rows(self, P, ids: np.ndarray) -> np.ndarray:
        """The n-gram table rows of ids [tokens, heads] -> [tokens, heads * width] bf16 bits; each
        distinct row read once (see RowReader)."""
        n_rows, width = P["shards"][0].shape
        uniq, inv = np.unique(ids.reshape(-1), return_inverse=True)
        shard, row = np.divmod(uniq, n_rows)
        packed = P.get("packed", False)           # int4 (ngram_table.py)
        got = np.empty((len(uniq), ngram_table.ROW_BYTES if packed else width * 2), np.uint8)
        jobs = []
        for s in np.unique(shard):
            m = np.nonzero(shard == s)[0]
            jobs.append((P["tables"][s], row[m], m))
        self.w.rows.read(jobs, got)
        got = ngram_table.unpack(got) if packed else got.view(np.uint16)
        return got[inv].reshape(ids.shape[0], -1)

    # ---- blocks
    def _hc_mix(self, hcw, hn: DT, T: int, nT: int, inj: DT | None) -> DT:
        """GatedResidual mix of the normed streams hn -> block input [T, H]; writes inj if given."""
        c = self.cfg
        out = DT.empty((T, c.hidden_size), "bf16")
        if isinstance(hcw["dc"], (QWeight, Q4Weight)) and T <= 16:
            # decode: N = 272, K = 8192 gives the plain GEMM only 17 blocks; split over K to fill the GPU
            # (prefill keeps the plain GEMM: enough rows, and the same summation order as before)
            d = Q.matmul_splitk(hn, hcw["dc"])
        else:
            d = matmul(hn, hcw["dc"], DT.empty((T, hcw["dc"].shape[0]), "f32")).view(1, T, -1)
        m = DT.empty((T, c.hc_lowrank), "bf16")
        Q.hc_act(d, m, inj, nT, c.hc_count)
        Q.matmul_hc_mix(m, hcw["up"], hn, out, nT, c.hc_count)
        return out

    def _decode_plan(self, batch: ForwardBatch, max_blocks: int | None = None):
        """How decode attention over all keys is split, and its workspace, which grows with the context; a step that sees
        a selection of the keys needs neither. max_blocks: plan for up to this many KV blocks (a graph serves every
        context up to it)."""
        c = self.cfg
        H, Hkv, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        splits, ws = (1, 0), None
        if batch.decode_info is not None and not self._sparse(batch):
            splits = attention.decode_splits(max_blocks or batch.max_decode_blocks)
            if splits[0] > 1:
                G, Bp, Sp = H // Hkv, pad16(batch.num_decode), pad16(splits[0])
                ws = (DT.empty((Bp, Hkv, Sp, G), "f32"), DT.empty((Bp, Hkv, Sp, G), "f32"),
                      DT.empty((Bp, Hkv, Sp, G, D), "f32"))
        return splits, ws

    @property
    def has_mtp(self) -> bool:
        return self.w.mtp is not None

    def _attention(self, i, L, cache: Qwen4Cache, h, batch: ForwardBatch, plan) -> DT:
        c = self.cfg
        T, nT = batch.padded_tokens, batch.num_tokens
        H, Hkv, D = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        Hi, Di = c.indexer_n_heads, c.indexer_head_dim
        kc, vc, tier = cache.k[i], cache.v[i], cache.host
        host = (tier.k[i], tier.v[i]) if tier else None
        qkv = matmul(h, L["qkv"])
        q = DT.empty((T, H, D), "bf16")
        attention.qk_norm_rope_store(qkv, batch.positions, batch.slot_mapping, L["q_norm"], L["k_norm"],
                                     self.inv_freq, q, kc, vc, c.rms_norm_eps, H, Hkv, D, c.rotary_dim,
                                     n_tokens=nT, mrope_section=c.mrope_section, host=host)
        # indexer: its keys are stored at every step, the selection made only past the budget
        qi = DT.empty((T, Hi, Di), "bf16")
        indexer.store_keys(matmul(h, L["idx_qk"]), batch.positions, batch.group_positions, batch.slot_mapping, L["idx_qn"],
                           L["idx_kn"], self.inv_freq, qi, cache.ik[i], cache.ig[i], c.rms_norm_eps, Hi, Di, c.rotary_dim, nT,
                           G=c.indexer_group, mrope_section=c.mrope_section, host=tier.ik[i] if tier else None)
        attn = DT.empty((T, H, D), "bf16")
        gate = attention.gate_view(qkv, H, Hkv, D)
        staged = None
        if tier and batch.prefill_blocks:
            staged = tier.stage(i, tier.runs(batch.prefill_blocks))
        prefill = lambda f, **kw: f(q, kc, vc, gate, attn, batch.block_tables, batch.prefill_tiles, D ** -0.5,
                                    host=staged or host, **kw)
        sel = None
        if self._sparse(batch):
            budget = c.indexer_budget // c.indexer_group
            sel = DT.empty((T, budget), "i32"), DT.empty((T,), "i32")
            for row0, rows, tile0, tiles, parts in batch.mask_parts:
                mask, *_ = indexer.select(qi, cache.ig[i], batch.block_tables, batch.tok_seq, nT, budget, Di,
                                          G=c.indexer_group, prefill_tiles=batch.prefill_tiles,
                                          decode_info=batch.decode_info, BQ=PREFILL_BQ, parts=parts, mask_rows=rows,
                                          out=sel)
                for t0, nt, selects in batch.tile_runs(tile0, tiles, self._selects_from):
                    if selects:
                        prefill(attention.attention_prefill_sparse, n_tiles=nt, tile0=t0, mask=mask, mask_row0=row0,
                                budget=budget, mask_group=c.indexer_group)
                    else:
                        prefill(attention.attention_prefill, n_tiles=nt, tile0=t0)
                del mask
        elif batch.prefill_tiles is not None:
            prefill(attention.attention_prefill, n_tiles=batch.num_prefill_tiles)
        if batch.decode_info is not None and sel:   # only the selected keys are read
            attention.attention_decode_sparse(q, kc, vc, gate, attn, batch.block_tables, batch.decode_info, *sel,
                                              D ** -0.5, batch.num_decode, group=c.indexer_group, host=host)
        elif batch.decode_info is not None:
            attention.attention_decode(q, kc, vc, gate, attn, batch.block_tables, batch.decode_info, D ** -0.5,
                                       n_decode=batch.num_decode, splits=plan[0], workspace=plan[1], host=host)
        return matmul(attn.view(T, H * D), L["o"])

    def _gdn(self, i, L, h, batch: ForwardBatch, cache: Qwen4Cache, bak=None, snap=({}, {}, {})) -> DT:
        c = self.cfg
        T, nT, nB = batch.padded_tokens, batch.num_tokens, batch.num_seqs
        Hk, Hv, Dk, Dv = c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, \
            c.linear_value_head_dim
        conv_dim, zdim = c.linear_conv_dim, Hv * Dv
        proj = matmul(h, L["in"])
        W = proj.shape[1]
        conv_out = DT.empty((T, conv_dim), "bf16")
        gdn.causal_conv1d(proj[:, :conv_dim], cache.conv[i], L["conv_wt"], batch.tok_info, batch.seq_info,
                          conv_out, n_tokens=nT, n_seqs=nB, backup=bak["conv"][i] if bak else None,
                          snapshot=snap[0].get(i))
        z = proj.as_strided((T, Hv, Dv), (W, Dv, 1), offset=conv_dim)
        fused = batch.gdn_prefill is None      # the norm runs in the delta rule's kernel
        core = None if batch.gdn_decode is None else DT.empty((T, Hv, Dv), "bf16")
        args = (conv_out.view(T, 2 * Hk + Hv, Dk), proj[:, conv_dim + zdim:], L["A_log"], L["dt_bias"], cache.ssm[i])
        if batch.gdn_prefill is not None:
            core = gdn.delta_rule_chunked(*args, batch.gdn_prefill, core, Hk, Hv, Dk, batch.gdn_chunks,
                                   n_seqs=batch.num_gdn_prefill, n_chunks=batch.num_gdn_chunks,
                                   snapshot=snap[1].get(i), snap_round=batch.snap_round)
        if batch.gdn_decode is not None:
            gdn.delta_rule_recurrent(*args, batch.gdn_decode, core, Hk, Hv, Dk, n_seqs=batch.num_gdn_decode,
                                     backup=(cache.ssm[i], *bak["inputs"][i]) if bak else None,
                                     norm=(z, L["norm"], c.rms_norm_eps) if fused else None)
        normed = core if fused else DT.empty((T, Hv, Dv), "bf16")
        if not fused:
            norm.rmsnorm_gated(core, z, L["norm"], normed, c.rms_norm_eps, sigmoid=True)
        return matmul(normed.view(T, zdim), L["out"])

    def _moe(self, i, L, h: DT, T: int, nT: int, update=None) -> DT | None:
        """update (x, inj, norm weight, hn): also add the output to the streams and norm them (hc_update)."""
        c, st = self.cfg, self.experts
        E, K, H, I = c.num_experts, c.num_experts_per_tok, c.hidden_size, c.moe_intermediate_size
        logits = matmul(h, L["router"], DT.empty((T, DC), "f32"))
        decode = nT <= st.max_tokens and T == st.max_tokens
        # decode: the routing goes to the step's routing buffer, read back after the step (maintain)
        idx = st.routes_dev[i].view(T, K) if decode else DT.empty((T, K), "i32")
        wt = DT.empty((T, K), "f32")
        Q.router_topk(logits, idx, wt, nT, E)
        if not decode:
            routing = self._readback.start(idx)      # read below, while the shared expert runs
        a8 = self.a8 and T > A8_ROWS          # int8 activations, quantized once for all the experts
        hq = quantize_act(h) if a8 else None
        gu = L["sh_gate_up"]
        with_shared = decode and isinstance(gu, QWeight) and isinstance(L["sh_down"], QWeight)
        if with_shared:       # in the experts' GEMMs
            ys = DT.empty((T, H), "bf16")
        else:
            ys = matmul(matmul_silu_mul(hq if a8 and getattr(gu, "a8", False) else h, gu), L["sh_down"])
        slot, pool_gu, pool_dn, host_gu, host_dn = st.layer(i)
        if decode:
            BM = 16
            nt = nT * K
            # a tile of BM rows per expert, one for each token: they all read h as it is
            if nT == 1:
                pos, exp = self._pair_layout(T, K, BM), idx.view(T * K)
            else:         # several tokens (a verify step, a batch) may share experts: found on the device
                exp, pos = Q.moe_align_decode(idx.view(T * K), nt, K, BM)
                pos = pos.view(T, K)
            A = nt * BM
        else:
            # prefill: rows grouped by expert (each expert's weights read once per row tile); the
            # host reads the routing and has the uncached experts copied in (ensure): the cached ones
            # come first, so their GEMMs run during the copies
            top = routing()[:nT].reshape(-1)
            if self._routes is not None:
                self._routes[i] = top.reshape(nT, K)
            BM = 16 if nT <= 16 else (32 if nT <= 256 else 64)
            order = np.argsort(top.astype(np.uint8 if E <= 256 else np.uint16), kind="stable")   # (a radix sort)
            counts = np.bincount(top, minlength=E)
            uniq = np.nonzero(counts)[0]
            counts = counts[uniq]
            first = np.cumsum(counts) - counts
            padded = -(-counts // BM) * BM
            groups = st.ensure(i, uniq, padded // BM, counts)
            by_group = np.concatenate([g for g, _ in groups])
            offs = np.empty(len(uniq), np.int64)      # first row of each expert, in the groups' order
            offs[by_group] = np.concatenate([[0], np.cumsum(padded[by_group])[:-1]])
            A = int(padded.sum())
            rowpos = np.arange(len(order)) + np.repeat(offs - first, counts)   # row of each sorted pick
            r = np.zeros(A, np.int32)
            r[rowpos] = order // K
            p = np.zeros((T, K), np.int32)
            p.reshape(-1)[order] = rowpos
            rows, pos = DT.from_numpy(r, sync=False), DT.from_numpy(p, sync=False)
        # a tile's inputs are dead once its gate/up GEMM has run: down writes over them
        eo = DT.empty((A, H), "bf16")
        if decode:
            h1 = DT.empty((A, I), "bf16")
        elif a8:
            # the int8 rows lie in the second half of eo: rows a .. b of the output end at byte 2 * b * H, the
            # inputs from row b on start at (A + b) * H, and the groups below go from the first row to the last
            h1 = QAct.empty(A, I)
            xr = QAct(DT(eo.buf, eo.ptr + A * H, (A, H), (H, 1), "i8"), DT.empty((A, H // GROUP), "f32"))
            elementwise.embedding(rows[:A], hq.q, xr.q)
            elementwise.embedding(rows[:A], hq.sx, xr.sx, BH=H // GROUP)
        else:
            h1, xr = DT.empty((A, I), "bf16"), eo
            elementwise.embedding(rows[:A], h, xr)   # row gather
        if decode:
            dst = Q.moe_fill_plan(exp, nt, slot, st.spare_dev[i], st.fill_dev[i]) if i < st.main_layers else None
            hs = DT.empty((T, I), "bf16") if with_shared else None
            shared = (gu, hs) if with_shared else None
            if self.a8 and self.A8_DECODE:
                Q.moe_gate_up_a8_decode(quantize_act(h), exp, nt, slot, pool_gu, host_gu, h1, BM, dst, shared)
            else:
                Q.moe_gate_up(h, exp, nt, slot, pool_gu, host_gu, h1, BM, dst, shared, same=True)
            Q.moe_down(h1, exp, nt, slot, pool_dn, host_dn, eo, BM, dst, (hs, L["sh_down"], ys) if with_shared else None)
        else:
            a = 0
            for g, group in groups:
                e_t = np.repeat(uniq[g], padded[g] // BM).astype(np.int32)
                nt = len(e_t)
                exp = DT.from_numpy(np.concatenate([e_t, np.zeros(pad16(nt) - nt, np.int32)]), sync=False)
                b = a + nt * BM
                st.ready(group)
                Q.moe_gate_up(xr[a:b], exp, nt, slot, pool_gu, host_gu, h1[a:b], BM)
                Q.moe_down(h1[a:b], exp, nt, slot, pool_dn, host_dn, eo[a:b], BM)
                a = b
            st.prefetch(i + 1)    # after the launches: the copies' host time runs beside these GEMMs
        if update is not None:
            x, inj, w, hn = update
            Q.moe_combine_update(eo, pos, wt, ys, logits, x, inj, w, hn, c.rms_norm_eps, nT, E, c.hc_count)
            return None
        out = DT.empty((T, H), "bf16")
        Q.moe_combine(eo, pos, wt, ys, logits, out, nT, E)
        return out

    def _pair_layout(self, T, K, BM):
        """[T, K] row of each choice of one token, whose experts have a tile each."""
        key = (T, K, BM)
        if key not in self._pairs:
            with Workspace.paused():
                self._pairs[key] = DT.from_numpy((np.arange(T * K) * BM).reshape(T, K).astype(np.int32))
        return self._pairs[key]

    def _ple(self, i, L, batch: ForwardBatch, cache: Qwen4Cache, hq: DT, emb: DT, bak=None, snap=({}, {}, {})):
        c, P = self.cfg, L["ple"]
        T, nT = batch.padded_tokens, batch.num_tokens
        HC = c.hc_count * c.hidden_size
        kp, vp = matmul(emb, P["key"]), matmul(emb, P["value"])
        gv, gvn = DT.empty((T, HC), "f32"), DT.empty((T, HC), "bf16")
        Q.ple_gate(kp, vp, hq, P["norm_key"], P["norm_conv"], gv, gvn, c.rms_norm_eps, nT, c.hc_count)
        del kp, vp
        conv = DT.empty((T, HC), "bf16")
        gdn.causal_conv1d(gvn, cache.ple_conv[i], P["conv_wt"], batch.tok_info, batch.seq_info, conv,
                          n_tokens=nT, n_seqs=batch.num_seqs, backup=bak["ple"][i] if bak else None,
                          snapshot=snap[2].get(i))
        return gv, conv

    def _next_norm(self, i):
        """Norm weight applied to the residual before layer i (the PLE query norm on PLE layers)."""
        w = self.w
        if i == len(w.layers):
            return w.mixer["norm"]
        L = w.layers[i]
        return L["ple"]["norm_query"] if "ple" in L else L["attn_hc"]["norm"]

    def _logits(self, h: DT, batch: ForwardBatch, head=None) -> DT | None:
        if batch.logit_rows is None:
            return None
        P = pad16(batch.num_logit_rows)
        sel = DT.empty((P, self.cfg.hidden_size), "bf16")
        elementwise.embedding(batch.logit_rows, h, sel)
        head = head if head is not None else self.w.lm_head
        logits = DT.empty((P, head.shape[0]), "f32")   # an MTP draft head may have fewer rows (SubsetHead)
        matmul(sel, head, logits)
        return logits

    @property
    def draft_requests(self) -> int:
        """How many requests at once gain from drafts with this expert cache, and not only from almost certain ones."""
        have = self.experts.num_slots - self.experts.with_states        # (several requests need most of the states)
        return next((n for n, slots in self.DRAFT_SLOTS if have >= slots), 1)

    def workspace(self, share: float):
        """Before a step: give its temporaries this share of the work_bytes (0: the step needs none, a decode step).
        They keep it until the next call."""
        self.experts.workspace(math.ceil(share * self.experts.work))

    def step(self, batch: ForwardBatch, cache: Qwen4Cache, collect: bool = False, snapshots=None, between=None) -> StepResult:
        """collect: keep each layer's residual streams ([num_tokens, 4H] f32) and expert choices.
        between: called after each layer but the last of a step that does not take the decode path. Decode steps of other
        sequences may run in there, with their rollbacks and MTP passes (not with collect)."""
        nT = batch.num_tokens
        self.experts.maintain()
        if self._decode_moe(batch):
            return self._step(batch, cache, collect, snapshots)
        self.experts.begin_prefill(nT)
        try:
            return self._step(batch, cache, collect, snapshots, between)
        finally:
            self.experts.end_prefill()

    def _step(self, batch: ForwardBatch, cache: Qwen4Cache, collect: bool, snapshots, between=None) -> StepResult:
        c, T, nT = self.cfg, batch.padded_tokens, batch.num_tokens
        emb, ngram = self._host_inputs(batch, cache)
        if self.use_graphs and not collect and self._graphable(batch):
            return self._graph_step(batch, cache, emb, ngram)
        self._collected = [] if collect else None
        self._routes = {} if collect else None   # layer -> [num_tokens, top_k] experts (debugging)
        snap = snapshots if batch.has_snapshot else ({}, {}, {})
        logits, h = self._body(batch, cache, self._host_rows(emb, T),
                               {i: self._host_rows(a, T) for i, a in ngram.items()}, self._decode_plan(batch),
                               self._backups(cache, batch), collect, snap, between)
        context, self._context = self._context, None
        if self._decode_moe(batch):
            self.experts.finish_step(nT, batch.num_seqs)
            if collect:
                dev.sync()
                r = self.experts.routes_host
                self._routes = {i: r[i, : nT * c.num_experts_per_tok].reshape(nT, -1).copy()
                                for i in range(c.num_hidden_layers)}
        return StepResult(logits, h, None, None, context)

    def _backups(self, cache: Qwen4Cache, batch: ForwardBatch):
        """What a verify step saves to be rolled back (kernels/gdn.py), a row per draft: GDN conv and PLE conv states
        (row j: a sequence's state after its first j + 1 tokens) and the tokens' inputs to the GDN's recurrence. The
        recurrent state before the step goes to a free slot of the cache (SeqInput.spare). The same buffers serve
        every step: the engine rolls back before the next one."""
        if batch.num_backups == 0:
            return None
        assert all(0 <= spare != slot for slot, (_, spare) in batch.host_backups.items())
        if self._bak is None:
            c, n = self.cfg, self.decode_tokens - 1
            new = lambda *shape: DT.empty((n,) + shape, "bf16")
            heads = 2 * c.linear_num_key_heads + c.linear_num_value_heads
            with Workspace.paused():
                self._bak = {"conv": {i: new(*t.shape[1:]) for i, t in cache.conv.items()},
                             "ple": {i: new(*t.shape[1:]) for i, t in cache.ple_conv.items()},
                             "inputs": {i: (new(heads, c.linear_key_head_dim), new(2 * c.linear_num_value_heads))
                                        for i in cache.ssm}}
        assert batch.num_backups < self.decode_tokens
        return self._bak

    def rollback(self, cache: Qwen4Cache, res: StepResult, kept: list[tuple[int, int, int]]):
        """After the last step (a verify): (slot, k, dst) writes the state of `slot` after the first k of its n tokens,
        0 < k < n, to the slot dst. dst = slot takes the others back, from the n-gram context as well."""
        c, ctx = self.cfg, self.cfg.ngram_size - 1
        info = np.zeros((pad16(len(kept)), 5), np.int32)
        for j, (slot, k, dst) in enumerate(kept):
            first, spare = self._step_backups[slot]
            info[j] = dst, first, k, -1, spare
            for d, src in ((cache.conv, "conv"), (cache.ple_conv, "ple")):
                for i in d:
                    d[i][dst].copy_(self._bak[src][i][first + k - 1])
            for i in c.ple_layers if dst == slot else ():
                cache.ple_ids[(i, slot)] = self._ple_hist[(i, slot)][: ctx + k][-ctx:].copy()
        info = DT.from_numpy(info, sync=False)
        for i, ssm in cache.ssm.items():
            L = self.w.layers[i]
            gdn.delta_rule_replay(L["A_log"], L["dt_bias"], ssm, info, (ssm, *self._bak["inputs"][i]),
                                  c.linear_num_key_heads, c.linear_num_value_heads, c.linear_key_head_dim, len(kept))

    # ---- multi-token prediction
    def mtp_step(self, batch: ForwardBatch, cache: Qwen4Cache, hidden: DT, hidden_rows: DT, head=None) -> StepResult:
        if self._decode_moe(batch):
            return self._mtp_step(batch, cache, hidden, hidden_rows, head)
        L = self.cfg.num_hidden_layers     # the MTP's experts: the store's last layer
        self.experts.begin_prefill(batch.num_tokens, L, L)
        try:
            return self._mtp_step(batch, cache, hidden, hidden_rows, head)
        finally:
            self.experts.end_prefill()

    def _mtp_step(self, batch: ForwardBatch, cache: Qwen4Cache, hidden: DT, hidden_rows: DT, head) -> StepResult:
        """Draft logits. batch.tokens are the next tokens (row p: the token at p + 1); hidden_rows
        [padded_tokens] picks each row's main-model final streams (position p) from `hidden`.

        Input streams: x[s] = fc_hidden(norm(hidden)[s]) + fc_embedding(norm(embedding)), with one RMS for
        all the streams of a token, as vLLM and SGLang do; then one attention + MoE layer with hyper-connections
        and the MTP's mixer before the LM head. This structure is inferred from the checkpoint (no reference code has the
        Qwen4 MTP); it agrees with the main model's next token 78% of the time (bench/qwen4_mtp_probe.py,
        swapped projections: 0%). The result's hidden is the MTP's final streams: they stand in for the
        main model's at the next position when drafting a second token."""
        c, m = self.cfg, self.w.mtp
        T, nT, eps, NS, H = batch.padded_tokens, batch.num_tokens, c.rms_norm_eps, c.hc_count, c.hidden_size
        e = self._host_rows(self._embeddings(batch), T)
        en = DT.empty((T, H), "bf16")
        norm.rmsnorm(e, m["pre_e"], en, eps)
        ye = matmul(en, m["fc_e"])                                   # [T, H] bf16
        del e, en           # as in _body: after a prefill chunk this pass has the chunk's memory peak
        xh = DT.empty((T, NS * H), "f32")
        elementwise.embedding(hidden_rows, hidden, xh)
        hh = DT.empty((T, NS * H), "bf16")
        norm.rmsnorm(xh, m["pre_h"], hh, eps)
        del xh
        x = matmul(hh.view(T * NS, H), m["fc_h"], DT.empty((T * NS, H), "f32")).view(T, NS * H)
        del hh
        hn = DT.empty((T, NS * H), "bf16")
        Q.hc_update(x, m["attn_hc"]["norm"], hn, eps, nT, Q.INJECT, y=ye, inj=self._ones_inj(T), NS=NS)
        del ye
        inj = DT.empty((T, 16), "f32")
        h = self._hc_mix(m["attn_hc"], hn, T, nT, inj)
        del hn
        y = self._attention("mtp", m, cache, h, batch, self._decode_plan(batch))
        del h
        hn = DT.empty((T, NS * H), "bf16")
        Q.hc_update(x, m["mlp_hc"]["norm"], hn, eps, nT, Q.INJECT, y=y, inj=inj, NS=NS)
        del y
        h = self._hc_mix(m["mlp_hc"], hn, T, nT, inj)
        del hn
        y = self._moe(c.num_hidden_layers, m, h, T, nT)   # the MTP's experts: the store's last layer
        del h
        hn = DT.empty((T, NS * H), "bf16")
        Q.hc_update(x, m["mixer"]["norm"], hn, eps, nT, Q.INJECT, y=y, inj=inj, NS=NS)
        h = self._hc_mix(m["mixer"], hn, T, nT, None)
        return StepResult(self._logits(h, batch, head), x, None, None)

    def _ones_inj(self, T: int) -> DT:
        """Injection weights of 1 for every stream: x[s] += y."""
        if T not in self._ones:
            with Workspace.paused():
                self._ones[T] = DT.from_numpy(np.ones((T, 16), np.float32))
        return self._ones[T]

    def _decode_moe(self, batch) -> bool:
        """Whether the MoE layers take the decode path (no host sync, see _moe)."""
        return batch.num_tokens <= self.experts.max_tokens and batch.padded_tokens == self.experts.max_tokens

    def _host_inputs(self, batch: ForwardBatch, cache: Qwen4Cache):
        """Host lookups: token embedding rows [num_tokens, H] and each PLE layer's n-gram rows (bf16 bits)."""
        self._step_backups = batch.host_backups
        ngram = {}
        for i in self.cfg.ple_layers:
            P = self.w.layers[i]["ple"]
            ngram[i] = self._ngram_lookup(i, P, batch, cache)
        return self._embeddings(batch), ngram

    def _embeddings(self, batch: ForwardBatch) -> np.ndarray:
        """[num_tokens, H] bf16 bits: the table's rows, and those of images. (The n-gram table goes by the placeholders'
        ids, as in transformers.)"""
        rows = self.w.embed[batch.host_tokens]
        for at, e in batch.host_embeds:
            rows[at : at + len(e)] = e
        return rows

    def _body(self, batch: ForwardBatch, cache: Qwen4Cache, e: DT, ngram: dict, plan, bak=None,
              collect: bool = False, snap=({}, {}, {}), between=None):
        """The step on the device: no host work (while an Arena is active each layer's temporaries
        are given back at its end). Returns (logits, final residual streams [T, 4H] f32: the MTP's
        input). bak: a verify step's state backups (_backups). between: see step."""
        c, w = self.cfg, self.w
        T, nT, eps = batch.padded_tokens, batch.num_tokens, c.rms_norm_eps
        HC = c.hc_count * c.hidden_size
        x = DT.empty((T, HC), "f32")
        inj = DT.empty((T, 16), "f32")
        arena = Arena.current
        # The normed streams live from one residual update to the next mix. Memory a prefill chunk does not
        # hold at its peak caches experts, so they (and y, h, ngram) are dropped once used; in a graph one
        # buffer serves every layer.
        keep = DT.empty((T, HC), "bf16") if arena else None
        new_hn = lambda: DT.empty((T, HC), "bf16") if keep is None else keep
        hn = new_hn()
        context = self.draft.new_context(T) if self.draft else None
        Q.hc_update(x, self._next_norm(0), hn, eps, nT, Q.INIT, y=e, NS=c.hc_count)
        del e
        for i, L in enumerate(w.layers):
            mark = arena.mark() if arena else 0
            if "ple" in L:
                gv, conv = self._ple(i, L, batch, cache, hn, ngram.pop(i), bak, snap)
                Q.hc_update(x, L["attn_hc"]["norm"], hn, eps, nT, Q.ADD, z1=gv, z2=conv, NS=c.hc_count)
                del gv, conv      # 192 MB in a 4096-token chunk, or they live until the end of the step
            h = self._hc_mix(L["attn_hc"], hn, T, nT, inj)
            del hn
            if context is not None and i in self.draft.taps:
                self.draft.add_context(i, h, context)
            if L["kind"] == "full_attention":
                y = self._attention(i, L, cache, h, batch, plan)
            else:
                y = self._gdn(i, L, h, batch, cache, bak, snap)
            del h
            hn = new_hn()
            Q.hc_update(x, L["mlp_hc"]["norm"], hn, eps, nT, Q.INJECT, y=y, inj=inj, NS=c.hc_count)
            del y
            h = self._hc_mix(L["mlp_hc"], hn, T, nT, inj)
            del hn
            if self._decode_moe(batch):
                hn = new_hn()
                self._moe(i, L, h, T, nT, (x, inj, self._next_norm(i + 1), hn))
                del h
            else:
                y = self._moe(i, L, h, T, nT)
                del h
                hn = new_hn()
                Q.hc_update(x, self._next_norm(i + 1), hn, eps, nT, Q.INJECT, y=y, inj=inj, NS=c.hc_count)
                del y
            if collect:
                self._collected.append(x.numpy()[:nT])
            if arena:
                arena.reset(mark)
            if between is not None and i + 1 < len(w.layers):
                self.experts.settle(i)
                between()
        h = self._hc_mix(w.mixer, hn, T, nT, None)
        self._context = context      # (the steps in `between` have set theirs before)
        return self._logits(h, batch), x

    # ---- CUDA graphs for decode steps
    def _graphable(self, batch: ForwardBatch) -> bool:
        return (batch.prefill_tiles is None and batch.gdn_prefill is None and self._decode_moe(batch)
                and batch.num_decode == batch.num_tokens)   # decode steps, verify steps among them

    def _graph_step(self, batch: ForwardBatch, cache: Qwen4Cache, emb: np.ndarray, ngram: dict) -> StepResult:
        """A decode step as one CUDA graph launch (instead of ~950 kernel launches from Python).

        One graph per (tokens, sequences, block table width, sparse attention, no logits): which tokens belong to which
        sequence is in the arrays. Every graph records the addresses of the same
        cache and weights and of its own input buffers, and they share one arena for temporaries
        (graphs never run at the same time). The batch's arrays and the host lookups are copied into
        the input buffers before the launch. A new key runs eagerly once (compiling any new kernel
        shapes), and is captured the next time it comes."""
        if self._graph_cache is not cache:   # graphs hold the cache's addresses: new cache, new graphs
            self._graphs.clear()
            self._graph_cache = cache
        key = batch.num_tokens, batch.num_seqs, batch.block_tables.shape, self._sparse(batch), batch.logit_rows is None
        bak = self._backups(cache, batch)
        g = self._graphs.get(key)
        if g is None:
            self._graphs[key] = "seen"
            plan = self._decode_plan(batch, batch.block_tables.shape[1])
            T = batch.padded_tokens
            logits, h = self._body(batch, cache, self._host_rows(emb, T),
                                   {i: self._host_rows(a, T) for i, a in ngram.items()}, plan, bak)
            self.experts.finish_step(batch.num_tokens, batch.num_seqs)
            context, self._context = self._context, None
            return StepResult(logits, h, None, None, context)
        if g == "seen":
            with Workspace.paused():
                g = self._capture(batch, cache, emb, ngram, bak)
        self._graphs.pop(key)
        self._graphs[key] = g                    # in order of last use
        g.feed(batch, emb, ngram)
        g.graph.launch(dev.stream())
        self.experts.finish_step(batch.num_tokens, batch.num_seqs)
        return StepResult(g.logits, g.hidden, None, None, g.context)

    def _capture(self, batch, cache, emb, ngram, bak) -> "_DecodeGraph":
        live = [k for k, g in self._graphs.items() if g != "seen"]
        if len(live) >= self.MAX_GRAPHS:         # the least recently used one makes room
            dev.sync()
            self._graphs.pop(live[0]).graph.close()
        g = _DecodeGraph(batch, emb, ngram)
        g.feed(batch, emb, ngram)
        if self._arena is None:
            self._arena = Arena(int(float(os.environ.get("SERVE_QWEN4_GRAPH_ARENA_MB", "64")) * 2**20))
        dev.sync()
        gb = dev.stream().create_graph_builder()
        gb.begin_building()
        with dev.use_stream(gb.stream), self._arena:
            plan = self._decode_plan(g.batch, batch.block_tables.shape[1])   # its workspace: in the arena too
            g.logits, g.hidden = self._body(g.batch, cache, g.emb, dict(g.ngram), plan, bak)
            g.context, self._context = self._context, None
        gb.end_building()
        g.graph = gb.complete()
        log.debug("captured a decode graph for %d tokens of %d sequences, block table %s (arena %.0f MB used)",
                  batch.num_tokens, batch.num_seqs, batch.block_tables.shape, self._arena.peak / 2**20)
        return g

