"""Prefix caching for a hybrid (full attention + Gated DeltaNet) model.

KV blocks of full-attention layers can be shared block by block, but a DeltaNet
layer's recurrent state summarizes the whole prefix, so it cannot be split into
blocks. An entry therefore pairs:

  * the KV blocks covering positions [0, p), shared by reference count, and
  * a snapshot of every DeltaNet layer's conv + recurrent state at position p.

p is always a multiple of the block size, so a request that reuses an entry
writes its own tokens into fresh blocks and never touches shared ones. The
engine takes snapshots (Engine._snap_points)

  * at the prompt length rounded down to a block boundary: a later request whose
    prompt extends that prompt reuses it, which covers multi-turn chat and
    repeated prompts,
  * at the end of the system prompt (tools included), so that conversations with
    the same system prompt share it (Engine._find_shared_prefix),
  * about every 4,000 tokens of a long prompt, for another question about the same
    document, and where the prompts of two such questions part, for the next one,
  * at the end of the answer, which the next turn of a chat repeats
    (Engine._keep_answer).

A prompt's snapshot is written by the prefill step itself, in the middle of its chunk
(see kernels/gdn.py): `reserve` hands out an entry with a snapshot row before the step and
`commit` registers it after the step. An answer's is copied from a state slot (`save`).

Qwen4 has two more pieces of per-sequence state: the PLE conv state (snapshotted
like a DeltaNet conv state) and the n-gram context on the host (its last tokens,
which the cache rebuilds from the prompt: `load_host_state`).
"""

import logging
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field

from cuda.core import Buffer, LegacyPinnedMemoryResource
from cuda.core.utils import copy_batch

from qwen4_cutile.model.config import Qwen4Config
from qwen4_cutile.model.qwen4 import pinned
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DTYPES

log = logging.getLogger("qwen4_cutile.cache")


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

    def count(self, block: int) -> int:
        """How many requests and cache entries hold it."""
        return self.ref[block]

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

    def count(self, block: int) -> int:
        return self.gpu.count(block) if block < self.first else self.host.count(block - self.first)

    def lend_idle(self):
        self.gpu.lend_idle()


class HostBlocks:
    """KV blocks in pinned host memory, bit for bit, for entries of the prefix cache that make room on the GPU. A block is
    found by the tokens up to its end (Request.keys), so entries that begin with the same ones share it. The memory is
    taken in pieces when it is needed, and kept."""
    PIECE = 2**28           # bytes (60 ms)
    LEAVE = 3 * 2**30       # bytes of host memory that stay available to everything else

    def __init__(self, regions: list[tuple[int, int, int]], limit: int):
        """regions: of the blocks on the GPU (Qwen4Cache.regions). limit: bytes."""
        self.regions = regions
        self.block_bytes = sum(n for _, n, _ in regions)
        self.most = limit // self.block_bytes       # blocks
        self.per_piece = max(1, self.PIECE // self.block_bytes)
        self.pieces = []
        self.at: dict[int, int] = {}                # key -> block
        self.key, self.ref, self.free = [], [], deque()

    def _room(self) -> bool:
        """Is there a free block, if necessary in another piece of memory?"""
        if self.free:
            return True
        n = min(self.per_piece, self.most - len(self.ref))
        if n <= 0:
            return False
        if dev.available_ram() - n * self.block_bytes < self.LEAVE:
            self.most = len(self.ref)
            log.warning("the prefix cache takes no more host memory than the %.1f GB it has: too little is available",
                        self.most * self.block_bytes / 1e9)
            return False
        self._take(n * self.block_bytes)
        self.free += range(len(self.ref), len(self.ref) + n)
        self.key += [None] * n
        self.ref += [0] * n
        return True

    def _take(self, n: int):
        self.pieces.append(LegacyPinnedMemoryResource().allocate(n))

    def put(self, key: int) -> tuple[int, bool] | None:
        """The block for these tokens, held once more, and whether it is new, to be copied into. None: there is no room."""
        b = self.at.get(key)
        new = b is None
        if new:
            if not self._room():
                return None
            b = self.at[key] = self.free.popleft()
            self.key[b] = key
        self.ref[b] += 1
        return b, new

    def incref(self, blocks):
        for b in blocks:
            self.ref[b] += 1

    def decref(self, blocks):
        for b in blocks:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                del self.at[self.key[b]]
                self.free.append(b)

    def copy(self, pairs: list[tuple[int, int]], out: bool):
        """Copy blocks, (on the GPU, in host memory) each: out of the GPU, or back. On the compute stream: after the kernels
        that wrote them, and before whatever is launched later."""
        gpu, host = [], []
        for b, h in pairs:
            at = int(self.pieces[h // self.per_piece].handle) + h % self.per_piece * self.block_bytes
            for first, n, step in self.regions:
                gpu.append(Buffer.from_handle(first + b * step, n))
                host.append(Buffer.from_handle(at, n))
                at += n
        if pairs:
            copy_batch(dev.stream(), *((gpu, host) if out else (host, gpu)))


@dataclass
class Entry:
    pos: int            # tokens covered (multiple of block size)
    blocks: list[int]   # KV blocks for [0, pos) on the GPU, or none: then they are in host memory
    snap: int           # snapshot row holding the DeltaNet state at pos
    keys: list[int] = field(default_factory=list)      # of the request that made it (Request.keys) ...
    end: int = 0        # ... and the end of its prompt (Request.prompt_end)
    kind: str = "end"   # of the prompt; "answer": of the answer; "system": of the system prompt; "inner": inside a long
                        # prompt; "fork": where requests part
    used: float = 0.0   # PrefixCache.clock at its last use
    host: list[int] = field(default_factory=list)      # copies of the KV blocks (HostBlocks): all, none, or the first ones


def common_blocks(a: list[int], b: list[int]) -> int:
    """How many blocks two requests have in common from the start (their Request.keys)."""
    return bisect_left(range(min(len(a), len(b))), True, key=lambda k: a[k] != b[k])


class PrefixCache:
    """Which entry goes when a snapshot row is needed (greedy-dual): the one with the least worth, which is the number of
    tokens to compute again without it, from the next shorter entry on, times how likely it is to be used. That is
    counted from `clock` at its last use, which rises to the worth of what goes: so an entry that saves much stays for
    longer, but not for ever. (Not when an unlikely one goes. Else a round of 16 chats, each of which replaces its own
    entries, would age those of the chats that come last.)"""
    # How likely that is for an entry that others extend.
    INNER = 0.5         # the last one inside a prompt: for another question about the same document
    BESIDE = 0.05       # the end of a prompt, beside the end of its answer, which the next turn of the chat starts from. Or the
                        # other way round, if the client does not send answers back as they were: without the thoughts
    PASSED = 0.02       # one that another request has gone on from
    CHEAP = 1024        # tokens (0.3 s) to compute again rather than take one more step for a snapshot

    def __init__(self, cfg: Qwen4Config, cache, pool: BlockPool, num_snapshots: int, block_size: int,
                 host: HostBlocks | None = None):
        """host: for the KV blocks of entries that give theirs on the GPU back (without: such an entry is dropped)."""
        self.cache, self.pool, self.bs, self.host = cache, pool, block_size, host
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
        self.entries: dict[int, Entry] = {}     # by key, the least recently used first
        self.clock = 0.0
        self.answers_come_back = True       # as they were: in the last chat that went on
        self.free_snaps = deque(range(num_snapshots))
        self.hits = 0
        self.hit_tokens = 0

    def _key(self, keys: list[int], pos: int) -> int:
        return keys[pos // self.bs - 1]

    def touch(self, keys: list[int], pos: int) -> bool:
        """Mark the entry for the first pos tokens as just used, if there is one."""
        e = self.entries.pop(self._key(keys, pos), None) if pos else None
        if e is not None:
            e.used = self.clock
            self.entries[self._key(keys, pos)] = e
        return e is not None

    def lookup(self, keys: list[int], tokens: int) -> Entry | None:
        """The longest entry for a beginning of a request (keys: Request.keys) that leaves at least one of its tokens to
        compute."""
        return max((e for key, e in self.entries.items() if e.pos < tokens and self._key(keys, e.pos) == key),
                   key=lambda e: e.pos, default=None)

    def parting(self, keys: list[int]) -> int:
        """Where a request parts from an earlier prompt, in whole blocks: there may be no state for it. 0 if it does not, also
        if it goes on from the end of that prompt (the next turn of a chat)."""
        both = ((common_blocks(keys, e.keys) * self.bs, e.end) for e in self.entries.values())
        return max((pos for pos, end in both if pos < end), default=0)

    def _longer(self, entry: Entry, new: Entry | None = None) -> list[Entry]:
        """The entries that extend this one (new: that is to be added)."""
        key = self._key(entry.keys, entry.pos)
        return [e for e in (*self.entries.values(), new)
                if e is not None and e.pos > entry.pos and self._key(e.keys, entry.pos) == key]

    def learn(self, entry: Entry, tokens: int, parts: bool):
        """What a request with so many tokens that starts from this entry tells about the next ones (parts: it has nothing
        more in common with those before it)."""
        longer = self._longer(entry)
        if entry.kind == "answer":
            self.answers_come_back = True
        elif entry.kind == "end" and tokens > entry.pos + self.bs and any(
                e.kind == "answer" and e.keys is entry.keys for e in longer):
            self.answers_come_back = False
        if parts and any(e.keys is not entry.keys or entry.kind == "inner" for e in longer):
            entry.kind = "fork"

    def pin(self, entry: Entry) -> list[int]:
        """Hold the entry's KV blocks for a request: they stay whatever goes. -> Those on the GPU. If there are none, they are
        in host memory until `fetch` or `unpin`."""
        self.touch(entry.keys, entry.pos)
        self.pool.incref(entry.blocks)
        if not entry.blocks:
            self.host.incref(entry.host)
        return list(entry.blocks)

    def unpin(self, entry: Entry):
        """The request does not start after all (it gives the blocks on the GPU back itself)."""
        if not entry.blocks:
            self.host.decref(entry.host)

    def fetch(self, entry: Entry, blocks: list[int]):
        """Copy the KV of a pinned entry to the first of the request's blocks if it is in host memory only. The entry then
        shares them with the request, and keeps its copy there."""
        if not entry.blocks:
            entry.blocks = blocks[: entry.pos // self.bs]
            self.host.copy(list(zip(entry.blocks, entry.host)), out=False)
            self.pool.incref(entry.blocks)
            self.host.decref(entry.host)

    def load(self, entry: Entry, slot: int, ids: list[int] | None = None):
        """Copy the entry's DeltaNet state into `slot` (ids: the last block of tokens before entry.pos, or more of them,
        for state the cache keeps on the host). Safe right after an eviction of the entry: the snapshot is only
        overwritten by a later insert, which is ordered after this copy."""
        for i in self.conv:
            self.cache.conv[i][slot].copy_(self.conv[i][entry.snap])
            self.cache.ssm[i][slot].copy_(self.ssm[i][entry.snap])
        for i in self.ple:
            self.cache.ple_conv[i][slot].copy_(self.ple[i][entry.snap])
        if hasattr(self.cache, "load_host_state"):
            self.cache.load_host_state(slot, ids)
        self.hits += 1
        self.hit_tokens += entry.pos

    def save(self, slot: int, snap: int):
        """Copy the state in `slot` to the reserved row `snap` (2.6 ms of the GPU's time)."""
        for rows, states in zip(self.snapshots, (self.cache.conv, self.cache.ssm, getattr(self.cache, "ple_conv", {}))):
            for i in rows:
                rows[i][snap].copy_(states[i][slot])

    def reserve(self, keys: list[int], pos: int, kind: str, end: int) -> Entry | None:
        """A new entry for the first pos tokens of a request (end: of its prompt), to be committed once the state there is in
        its snapshot row, or else cancelled. None if there is one already or every row is taken. Evicting here is safe for
        the same reason as in load."""
        assert pos % self.bs == 0 and pos > 0
        if self.touch(keys, pos):
            return None
        new, shorter = Entry(pos, [], -1, keys, end, kind), self.lookup(keys, pos)
        if shorter is not None and shorter.host:    # (its copies stay when it goes, maybe right now)
            new.host = list(shorter.host)
            self.host.incref(new.host)
        if self.free_snaps or self.evict_one(new):
            new.snap = self.free_snaps.popleft()
            return new
        self.cancel(new)
        return None

    def cancel(self, entry: Entry):
        """A reserved entry will not be committed."""
        if entry.host:
            self.host.decref(entry.host)
        if entry.snap >= 0:
            self.free_snaps.append(entry.snap)

    def commit(self, entry: Entry, blocks: list[int]):
        """Register a reserved entry, whose row now holds the state (blocks: the request's, from position 0)."""
        key = self._key(entry.keys, entry.pos)
        if key in self.entries:   # another request in the same step made it first
            self.cancel(entry)
            return
        entry.blocks, entry.used = blocks[: entry.pos // self.bs], self.clock
        self.pool.incref(entry.blocks)
        self.entries[key] = entry

    def _likely(self, entry: Entry, new: Entry | None = None) -> float:
        longer = self._longer(entry, new)
        if entry.kind in ("system", "fork"):
            return 1
        if any(e.keys is not entry.keys or e.kind == "inner" for e in longer):
            return self.PASSED
        if entry.kind == "inner":
            return self.INNER if longer else 1
        beside = not self.answers_come_back if entry.kind == "answer" else longer and self.answers_come_back
        return self.BESIDE if beside else 1

    def _worth(self, entry: Entry, new: Entry | None) -> float:
        shorter = self.lookup(entry.keys, entry.pos)
        return entry.used + self._likely(entry, new) * (entry.pos - (shorter.pos if shorter else 0))

    def evict_one(self, new: Entry | None = None) -> bool:
        """Drop an entry for its snapshot row, which `new` will get. False if there is none."""
        if not self.entries:
            return False
        worth = {key: self._worth(e, new) for key, e in self.entries.items()}
        key = min(worth, key=worth.get)     # (of equals the least recently used)
        if self._likely(self.entries[key], new) > self.BESIDE:
            self.clock = max(self.clock, worth[key])
        self._drop(key)
        return True

    def free_blocks(self, copies: int = 1 << 30) -> bool:
        """KV blocks on the GPU back from the least recently used entry whose last one nobody else holds. (Not from one that
        another entry extends, as they are that one's too.) They go to host memory (copies: so many of them at most, the rest
        with the next calls); if there is no room for them, the entry is dropped. False if there is no such entry."""
        key = next((k for k, e in self.entries.items() if e.blocks and self.pool.count(e.blocks[-1]) == 1), None)
        if key is None:
            return False
        e, new, n = self.entries[key], [], self.entries[key].pos // self.bs
        fits = self.host is not None and n <= self.host.most
        while fits and len(e.host) < n and len(new) < copies:
            k = len(e.host)
            got = self.host.put(e.keys[k])
            if got is None:
                fits = self._free_host(e)
                continue
            e.host.append(got[0])
            if got[1]:
                new.append((e.blocks[k], got[0]))
        if not fits:
            self._drop(key)
            return True
        self.host.copy(new, out=True)
        if len(e.host) == n:
            self.pool.decref(e.blocks)
            e.blocks = []
        return True

    def _free_host(self, keep: Entry) -> bool:
        """Blocks in host memory back: from the least recently used entry that is on the GPU as well, or else by dropping the
        least recently used one whose last block nobody else holds. False if there is neither."""
        both = next((e for e in self.entries.values() if e.blocks and e.host and e is not keep), None)
        if both is not None:
            self.host.decref(both.host)
            both.host = []
            return True
        key = next((k for k, e in self.entries.items() if not e.blocks and self.host.ref[e.host[-1]] == 1), None)
        if key is not None:
            self._drop(key)
        return key is not None

    def _drop(self, key: int):
        e = self.entries.pop(key)
        self.pool.decref(e.blocks)
        if e.host:
            self.host.decref(e.host)
        self.free_snaps.append(e.snap)
