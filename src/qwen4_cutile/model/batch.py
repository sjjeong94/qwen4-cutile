"""Batch description shared by the engine and the model: which tokens of which sequences one
forward step processes (any mix of prefill chunks, decodes and speculative verifies)."""

from dataclasses import dataclass, field
from itertools import groupby

import numpy as np

from qwen4_cutile.kernels import attention, gdn
from qwen4_cutile.kernels.common import pad16
from qwen4_cutile.model.mrope import RopePositions
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

PREFILL_BQ = attention.PREFILL_BQ
GROUP = 4      # positions of an indexer key group (Qwen4Config.indexer_group)


def select_rows(groups: int) -> tuple[int, int]:
    """Tokens of a step whose key masks (a byte per group) and whose scores (4 bytes) are held at a time: at most
    128 MB each, and never more than the 8192 and 1024 used up to 64K and 128K tokens of context."""
    fit = lambda item, most: max(PREFILL_BQ, min(most, 2**27 // (item * groups)) // PREFILL_BQ * PREFILL_BQ)
    return fit(1, 8192), fit(4, 1024)


@dataclass
class SeqInput:
    """One sequence's slice of a forward step."""
    tokens: list[int]          # new tokens to process this step
    start_pos: int             # absolute position of tokens[0] (= tokens already cached)
    slot: int                  # GDN state slot
    block_table: list[int]     # KV blocks covering positions [0, start_pos + len(tokens))
    decode: bool | None = None  # decode path (one attention entry per token, recurrent GDN); default n == 1
    logit_rows: int = 1        # logits for this many trailing tokens
    snapshot: tuple[int, int] | None = None  # prefill only: (prefix snapshot row or -1, token offset 0 < o <= n)
    next_tokens: list[int] | None = None  # prefill only: the tokens expected to follow in the next step (a hint:
                                          # Qwen4 reads their n-gram rows while this step runs)
    spare: int = -1            # verify only (decode, n > 1): a free state slot, which takes a copy of the recurrent state
    embeds: list[tuple[int, np.ndarray]] = field(default_factory=list)  # tokens that are not text: (index of the first,
                                                                        # their embeddings as bf16 bits [n, hidden])
    rope: RopePositions | None = None   # rotary positions, for a sequence with images (None: those in the sequence)


class ForwardBatch:
    """Host-built metadata for one step, uploaded to the GPU.

    Every array whose length depends on the batch is padded to a multiple of 16
    (cuTile compiles one variant per shape class), so one compiled kernel serves
    every batch. Padded token rows are computed but never used; kernels that
    write state are launched with the real counts.

    A decode-path sequence with n > 1 tokens (a speculative verify) gets n - 1 GDN
    backup rows, consecutive from its seq_info backup column: row j holds the state
    after its first j + 1 tokens, so any rejected suffix can be rolled back (see
    kernels/gdn.py and Qwen4Model.rollback). Rows are numbered in sequence order.

    A prefill sequence with a snapshot writes its GDN state after `offset` tokens to that row of the
    prefix cache's snapshot tensors (Qwen4Model.step's `snapshots`). Row -1 only rounds the state
    there, as if the prefill had stopped at the offset.
    """

    def __init__(self, seqs: list[SeqInput], block_size: int):
        tokens, positions, group_positions, slots, tok_info, seq_info, tok_seq = [], [], [], [], [], [], []
        gdn_prefill, gdn_decode = [], []
        tiles, decode, logit_rows, logit_meta = [], [], [], []
        self.num_backups = 0
        self.prefill_blocks = set()   # KV blocks prefill attention reads (for the host tier's staging)
        self.host_backups = {}      # slot -> (its first backup row, its spare slot) (verifying sequences)
        self.has_snapshot = self.snap_round = False
        max_blocks = pad16(max(len(s.block_table) for s in seqs))
        B = len(seqs)
        bt = np.zeros((pad16(B), max_blocks), np.int32)
        row = 0
        for b, s in enumerate(seqs):
            n = len(s.tokens)
            assert n > 0
            bt[b, : len(s.block_table)] = s.block_table
            at = np.arange(s.start_pos, s.start_pos + n)
            for out, seq in (positions, at), (group_positions, at - at % GROUP):     # (t, h, w) of each token, and of
                out.append(s.rope.at(seq) if s.rope else np.repeat(seq[:, None], 3, axis=1))    # its group's first
            for j, tok in enumerate(s.tokens):
                p = s.start_pos + j
                tokens.append(tok)
                slots.append(s.block_table[p // block_size] * block_size + p % block_size)
                tok_info.append((j, s.slot))
                tok_seq.append((b, p))
            is_decode = n == 1 if s.decode is None else s.decode
            bak = -1
            if is_decode and n > 1:
                bak, self.num_backups = self.num_backups, self.num_backups + n - 1
                self.host_backups[s.slot] = bak, s.spare
            sn, off = s.snapshot or (-1, 0)
            if s.snapshot is not None:
                assert not is_decode and 0 < off <= n
                self.snap_round = True
                self.has_snapshot |= sn >= 0
            seq_info.append((s.slot, row, n, bak, sn, off))
            if is_decode:
                gdn_decode.append((s.slot, row, n, bak, s.spare))
                for j in range(n):
                    decode.append((row + j, s.start_pos + j + 1, b))
            else:
                gdn_prefill.append((s.slot, row, n, *(s.snapshot or ())))
                self.prefill_blocks.update(s.block_table[: -(-(s.start_pos + n) // block_size)])
                for o in range(0, n, PREFILL_BQ):
                    tiles.append((b, row + o, min(PREFILL_BQ, n - o), s.start_pos + o))
            logit_rows += range(row + n - s.logit_rows, row + n)
            logit_meta += [(s.start_pos + n - s.logit_rows + j, b) for j in range(s.logit_rows)]
            row += n
        self.num_tokens, self.num_seqs = row, B
        self.block_size = block_size
        self.host_tokens = np.asarray(tokens, np.int64)   # host copy (Qwen4 embeds on the host)
        rows = np.cumsum([0] + [len(s.tokens) for s in seqs]).tolist()
        self.host_embeds = [(at + j, e) for at, s in zip(rows, seqs) for j, e in s.embeds]     # (row, embeddings)
        self.host_seqs = [(s.slot, len(s.tokens)) for s in seqs]   # (state slot, tokens) in row order
        self.host_next = [(s.slot, s.next_tokens) for s in seqs if s.next_tokens]   # see SeqInput.next_tokens
        self.logit_meta = logit_meta   # (position, sequence) of each logit row
        self.num_prefill_tiles, self.num_decode = len(tiles), len(decode)
        max_dec_blocks = max((-(-kv // block_size) for _, kv, _ in decode), default=1)
        self.max_decode_blocks = max_dec_blocks
        self.padded_tokens, self.padded_seqs = pad16(row), pad16(B)

        self.max_pos = max(p for _, p in tok_seq)
        gdn_prefill, chunks = gdn.chunk_table(gdn_prefill)
        self.num_gdn_chunks = len(chunks)
        self.host_tiles = tiles
        self.mask_parts = self._mask_parts(tiles, decode, max_blocks * block_size // GROUP)
        self.num_gdn_prefill, self.num_gdn_decode = len(gdn_prefill), len(gdn_decode)
        self.num_logit_rows = len(logit_rows)
        self._upload(tokens=(tokens, None), positions=(np.concatenate(positions), 3),
                     group_positions=(np.concatenate(group_positions), 3), slot_mapping=(slots, None), tok_info=(tok_info, 2),
                     tok_seq=(tok_seq, 2),     # (block table row, position) per token (Qwen4's indexer)
                     seq_info=(seq_info, 6), gdn_prefill=(gdn_prefill, 7), gdn_chunks=(chunks, 2),
                     gdn_decode=(gdn_decode, 5), prefill_tiles=(tiles, 4), decode_info=(decode, 3),
                     logit_rows=(logit_rows, None), block_tables=(bt, max_blocks))

    def _upload(self, **tables):
        """Make each (rows, width; None: 1-D) a GPU array of that name, or None if there are no rows. They are parts of one
        buffer (self.arrays): one copy, which takes half the time of ten small ones."""
        self.layout, size = {}, 0                      # name -> (offset, shape), in elements
        for name, (rows, width) in tables.items():
            n = pad16(len(rows)) if len(rows) else 0
            self.layout[name] = size, (n,) if width is None else (n, width)
            size += -(-n * (width or 1) // 64) * 64    # (each starts at a multiple of 256 bytes)
        host = np.zeros(size, np.int32)
        for (rows, width), (at, shape) in zip(tables.values(), self.layout.values()):
            if shape[0]:
                host[at : at + len(rows) * (width or 1)].reshape(-1, *shape[1:])[:] = rows
        # H2D from pageable memory is staged before the call returns, so no sync needed
        self.place(DT.from_numpy(host, sync=False))

    def place(self, arrays: DT):
        """Take the arrays from this buffer (see _upload)."""
        self.arrays = arrays
        for name, (at, shape) in self.layout.items():
            strides = (1,) if len(shape) == 1 else (shape[1], 1)
            setattr(self, name, arrays.as_strided(shape, strides, at) if shape[0] else None)

    def tile_runs(self, first: int, n: int, pos: int) -> list[tuple[int, int, bool]]:
        """Prefill tiles first .. first + n - 1 in runs of those with a query at position `pos` or later and of the
        others: [(first tile, tiles, whether they have one)]."""
        out = []
        for far, run in groupby(self.host_tiles[first : first + n], lambda t: t[3] + t[2] > pos):
            k = len(list(run))
            out.append((first, k, far))
            first += k
        return out

    @staticmethod
    def _mask_parts(tiles, decode, groups) -> list[tuple]:
        """How the indexer's selection is split to bound its memory: [(first row, rows, first tile, tiles, parts)],
        a mask each, with indexer.select's `parts` of it. Cut between prefill tiles or decode tokens (both lists
        are in row order, and together they cover every row)."""
        def cut(units, most, row, tile, dec):
            out, cur = [], [row, 0, tile, 0, dec, 0, 0]     # ..., decode entries, units
            for _, n, t, d in units:
                if cur[1] + n > most:
                    out.append(tuple(cur))
                    cur = [cur[0] + cur[1], 0, cur[2] + cur[3], 0, cur[4] + cur[5], 0, 0]
                for at, x in ((1, n), (3, t), (5, d), (6, 1)):
                    cur[at] += x
            return out + [tuple(cur)]
        mask_rows, score_rows = select_rows(groups)
        units = sorted([(q0, n, 1, 0) for _, q0, n, _ in tiles] + [(r, 1, 0, 1) for r, _, _ in decode])
        parts, done = [], 0
        for r0, nr, t0, nt, d0, _, nu in cut(units, mask_rows, 0, 0, 0):
            inner = cut(units[done : done + nu], score_rows, r0, t0, d0)
            parts.append((r0, nr, t0, nt, [p[:6] for p in inner]))
            done += nu
        return parts


@dataclass
class StepResult:
    logits: DT | None            # [pad16(num_logit_rows), vocab] f32, rows in ForwardBatch order
    hidden: DT                   # [padded_tokens, hidden] bf16: final-normed hidden state of every token (MTP input)
    conv_backup: dict | None     # GDN layer -> [rows, K-1, C] states after each verify token but the last
    ssm_backup: dict | None      # GDN layer -> [Bp, Hv, Dk, Dv]
    context: DT | None = None    # [padded_tokens, hidden] f32: what the DFlash2 draft model gets of every token
