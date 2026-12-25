"""Prefix caching for a hybrid (full attention + Gated DeltaNet) model.

KV blocks of full-attention layers can be shared block by block, but a DeltaNet
layer's recurrent state summarizes the whole prefix, so it cannot be split into
blocks. An entry therefore pairs:

  * the KV blocks covering positions [0, p), shared by reference count, and
  * a snapshot of every DeltaNet layer's conv + recurrent state at position p.

p is always a multiple of the block size, so a request that reuses an entry
writes its own tokens into fresh blocks and never touches shared ones. The
engine takes one snapshot per request, at its prompt length rounded down to a
block boundary. A later request whose prompt extends that prompt reuses it,
which covers multi-turn chat and repeated prompts. It takes another at the end
of the system prompt (tools included), if no entry covers that yet, so that
conversations with the same system prompt share it (Engine._find_shared_prefix),
and one at the end of the answer, which the next turn of a chat repeats
(Engine._keep_answer).

A prompt's snapshot is written by the prefill step itself, in the middle of its chunk
(see kernels/gdn.py): `reserve` hands out an entry with a snapshot row before the step and
`commit` registers it after the step. An answer's is copied from a state slot (`save`).

Qwen4 has two more pieces of per-sequence state: the PLE conv state (snapshotted
like a DeltaNet conv state) and the n-gram context on the host (its last tokens,
which the cache rebuilds from the prompt: `load_host_state`).
"""

from collections import OrderedDict, deque
from dataclasses import dataclass

from qwen4_cutile.model.config import Qwen4Config
from qwen4_cutile.model.qwen4 import pinned
from qwen4_cutile.runtime.tensor import DTYPES


class BlockPool:
    """KV block allocator with reference counts (blocks shared between requests and the cache)."""

    def __init__(self, num_blocks: int):
        self.ref = [0] * num_blocks
        self.free = deque(range(num_blocks))

    def __len__(self):
        return len(self.free)

    def alloc(self, n: int, long: bool = False) -> list[int]:
        """long: for a request too long for the GPU's part of the blocks (TieredPool)."""
        assert n <= len(self.free)
        out = [self.free.popleft() for _ in range(n)]
        for b in out:
            self.ref[b] = 1
        return out

    def incref(self, blocks):
        for b in blocks:
            self.ref[b] += 1

    def decref(self, blocks):
        for b in blocks:
            self.ref[b] -= 1
            assert self.ref[b] >= 0
            if self.ref[b] == 0:
                self.free.append(b)

    def lend_idle(self):
        """(LendingPool)"""


class LendingPool(BlockPool):
    """A BlockPool that lends its unused blocks to the model's expert cache (ExpertStore.lend, reclaim). Lent
    blocks count as free: alloc takes them back."""
    KEEP = 8        # blocks kept when lending, and taken back beyond what is needed, so that most allocations
    LEND_FROM = 24  # need no reclaim (it uploads the slot table); lend only from this many free ones on

    def __init__(self, num_blocks: int, store):
        super().__init__(num_blocks)
        self.store, self.lent = store, 0

    def __len__(self):
        return len(self.free) + self.lent

    def alloc(self, n: int, long: bool = False) -> list[int]:
        assert n <= len(self)
        if n > len(self.free):
            back = min(n - len(self.free) + self.KEEP, self.lent)
            self.free.extend(self.store.reclaim(back))
            self.lent -= back
        return super().alloc(n)

    def lend_idle(self):
        """Between steps."""
        if len(self.free) >= self.LEND_FROM:
            blocks = [self.free.popleft() for _ in range(len(self.free) - self.KEEP)]
            self.store.lend(blocks)
            self.lent += len(blocks)


class TieredPool:
    """Blocks on the GPU (`gpu`: a pool of its own, ids from 0) and then blocks in host memory (HostTier). A request
    gets GPU blocks while there are any; a long one gets host blocks from its start, since the few that would fit
    on the GPU save it little time and are worth more to short requests and the expert cache."""

    def __init__(self, gpu: BlockPool, host_blocks: int):
        self.gpu, self.host, self.first = gpu, BlockPool(host_blocks), len(gpu.ref)

    @property
    def free(self):
        return self.gpu.free        # (the warm-up's blocks)

    def __len__(self):
        return len(self.gpu) + len(self.host)

    def alloc(self, n: int, long: bool = False) -> list[int]:
        assert n <= len(self)
        near = max(0, n - len(self.host)) if long else min(n, len(self.gpu))
        if n > near:        # lowest ids first: staging copies ranges
            self.host.free = deque(sorted(self.host.free))
        return self.gpu.alloc(near) + [b + self.first for b in self.host.alloc(n - near)]

    def _each(self, blocks, f):
        getattr(self.gpu, f)([b for b in blocks if b < self.first])
        getattr(self.host, f)([b - self.first for b in blocks if b >= self.first])

    def incref(self, blocks):
        self._each(blocks, "incref")

    def decref(self, blocks):
        self._each(blocks, "decref")

    def lend_idle(self):
        self.gpu.lend_idle()


@dataclass
class Entry:
    pos: int            # tokens covered (multiple of block size)
    blocks: list[int]   # KV blocks for [0, pos)
    snap: int           # snapshot row holding the DeltaNet state at pos
    key: int = 0
    cost: int = 0       # tokens after the entry it extends
    shared: bool = False      # a system prompt
    passed: bool = False      # another entry extends it, and it is cheap: dropped before any that is not passed


class PrefixCache:
    CHEAP = 1024        # tokens (0.3 s) to compute again rather than drop an entry of another conversation

    def __init__(self, cfg: Qwen4Config, cache, pool: BlockPool, num_snapshots: int, block_size: int):
        self.cache, self.pool, self.bs = cache, pool, block_size
        self.capacity = num_snapshots
        # In pinned host memory: the step's kernels write a snapshot over PCIe, and a hit copies it back
        # (33 MB, 2.6 ms). On the GPU, 8 snapshots took the place of 160 experts.
        self.conv, self.ssm, self.ple, self._bufs = {}, {}, {}, []

        def rows(t):
            shape = (num_snapshots,) + t.shape[1:]
            buf, _, view = pinned(shape, DTYPES[t.dtype][2], t.dtype)
            self._bufs.append(buf)
            return view
        for i in cfg.linear_layers:
            self.conv[i], self.ssm[i] = rows(cache.conv[i]), rows(cache.ssm[i])
        for i, t in getattr(cache, "ple_conv", {}).items():   # Qwen4
            self.ple[i] = rows(t)
        self.snapshots = (self.conv, self.ssm, self.ple)   # what a model step writes the rows of
        self.entries: OrderedDict[int, Entry] = OrderedDict()   # key -> entry, LRU order
        self.free_snaps = deque(range(num_snapshots))
        self.hits = 0
        self.hit_tokens = 0

    def _keys(self, ids: list[int], max_blocks: int) -> list[int]:
        """keys[k] identifies ids[: (k + 1) * bs] (hash chain over full blocks)."""
        keys, h = [], 0
        for k in range(max_blocks):
            h = hash((h, tuple(ids[k * self.bs : (k + 1) * self.bs])))
            keys.append(h)
        return keys

    def key(self, ids: list[int], pos: int) -> int:
        """The key of the entry for ids[:pos] (pos: a positive multiple of the block size)."""
        return self._keys(ids, pos // self.bs)[-1]

    def touch(self, key: int | None):
        """Mark an entry as recently used, if it exists."""
        if key in self.entries:
            self.entries.move_to_end(key)

    def lookup(self, ids: list[int]) -> Entry | None:
        """Longest cached prefix that leaves at least one token to compute."""
        nb = (len(ids) - 1) // self.bs
        keys = self._keys(ids, nb)
        for k in range(nb - 1, -1, -1):
            e = self.entries.get(keys[k])
            if e is not None:
                self.entries.move_to_end(keys[k])
                return e
        return None

    def pin(self, entry: Entry) -> list[int]:
        """Reference the entry's blocks for a request (they survive even if the entry is evicted)."""
        self.pool.incref(entry.blocks)
        return list(entry.blocks)

    def load(self, entry: Entry, slot: int, ids: list[int] | None = None):
        """Copy the entry's DeltaNet state into `slot` (ids: the request's key ids, for state the
        cache keeps on the host). Safe right after an eviction of the entry: the snapshot is only
        overwritten by a later insert, which is ordered after this copy."""
        for i in self.conv:
            self.cache.conv[i][slot].copy_(self.conv[i][entry.snap])
            self.cache.ssm[i][slot].copy_(self.ssm[i][entry.snap])
        for i in self.ple:
            self.cache.ple_conv[i][slot].copy_(self.ple[i][entry.snap])
        if hasattr(self.cache, "load_host_state"):
            self.cache.load_host_state(slot, ids[: entry.pos])
        self.hits += 1
        self.hit_tokens += entry.pos

    def save(self, slot: int, snap: int):
        """Copy the state in `slot` to the reserved row `snap` (2.6 ms of the GPU's time)."""
        for rows, states in zip(self.snapshots, (self.cache.conv, self.cache.ssm, getattr(self.cache, "ple_conv", {}))):
            for i in rows:
                rows[i][snap].copy_(states[i][slot])

    def reserve(self, ids: list[int], pos: int, shared: bool = False) -> Entry | None:
        """A new entry for ids[:pos] (shared: a system prompt), to be committed once the state there is in its snapshot
        row. None if there is one already or every row is taken. Evicting here is safe for the same reason as in load."""
        assert pos % self.bs == 0 and pos > 0
        *before, key = self._keys(ids, pos // self.bs)
        if key in self.entries:
            self.entries.move_to_end(key)
            return None
        old = next((self.entries[k] for k in reversed(before) if k in self.entries), None)
        if old is not None:      # the conversation goes on from the new one: rather drop this than another conversation's
            old.passed = old.cost <= self.CHEAP and not old.shared
        if not self.free_snaps and not self.evict_one():
            return None
        return Entry(pos, [], self.free_snaps.popleft(), key, pos - (old.pos if old else 0), shared)

    def commit(self, entry: Entry, blocks: list[int]):
        """Register a reserved entry, whose row now holds the state (blocks: the request's, from position 0)."""
        if entry.key in self.entries:   # another request in the same step made it first
            self.free_snaps.append(entry.snap)
            return
        entry.blocks = blocks[: entry.pos // self.bs]
        self.pool.incref(entry.blocks)
        self.entries[entry.key] = entry

    def evict_one(self) -> bool:
        """Drop the least recently used entry, of the passed ones if there are any (frees its snapshot and its block
        references)."""
        if not self.entries:
            return False
        e = self.entries.pop(next((k for k, e in self.entries.items() if e.passed), next(iter(self.entries))))
        self.pool.decref(e.blocks)
        self.free_snaps.append(e.snap)
        return True
