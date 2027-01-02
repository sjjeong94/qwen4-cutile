"""Inference engine: continuous batching with chunked prefill on a dedicated GPU thread."""

import logging
import os
import queue
import random
import threading
import time
from collections import Counter, deque
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from qwen4_cutile.engine.detokenizer import IncrementalDetokenizer
from qwen4_cutile.engine.draft_head import SUBSET_TOKENS, SubsetHead, first_rows, select_tokens, take_rows
from qwen4_cutile.engine.hl import HLDrafter
from qwen4_cutile.engine.output_vocab import OutputVocab
from qwen4_cutile.engine.memory import fit_max_model_len, kv_room_hints
from qwen4_cutile.engine.prefix_cache import (BlockPool, HostBlocks, LendingPool, PrefixCache, TieredPool,
                                              common_blocks)
from qwen4_cutile.engine.prompt_lookup import PromptLookup
from qwen4_cutile.engine.request import Output, Request, Status
from qwen4_cutile.kernels import gemm, sampling
from qwen4_cutile.kernels.common import pad16
from qwen4_cutile.model.batch import ForwardBatch, SeqInput
from qwen4_cutile.model.registry import load_config, model_classes, tokenizer_dir
from qwen4_cutile.model.vision import VisionEncoder
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

log = logging.getLogger("qwen4_cutile.engine")


def _padded(values, dtype, length=None):
    """Upload a 1-D array zero-padded to `length` (default: next multiple of 16)."""
    a = np.zeros(length or pad16(len(values)), dtype)
    a[: len(values)] = values
    return DT.from_numpy(a, sync=False)


@dataclass
class EngineConfig:
    model_dir: str
    max_num_seqs: int = 16                 # concurrent sequences (GDN state slots)
    max_num_batched_tokens: int = 4096     # token budget per step (prefill chunk size). Larger chunks read each
                                           # uncached expert fewer times, but stall running decodes for longer
    decode_prefill_tokens: int = 0         # prefill tokens per step while some request decodes (0: no cap):
                                           # bounds the decode stall a long prefill causes
    long_prompt_share: float = 0.5         # share of the time that prompts of several steps get while there are other
                                           # requests (1: a chunk of them in every step)
    max_model_len: int = 32768
    block_size: int = 64
    num_kv_blocks: int | None = None       # None: one context of max_model_len, and more if there is room (_plan_offload_model)
    kv_offload: bool = False               # contexts longer than the GPU's KV blocks: more blocks in host memory
    num_host_kv_blocks: int = 0            # (set by the engine)
    gpu_memory_utilization: float | None = None     # share of the GPU's memory to use at most (None: all that is free)
    eos_token_ids: tuple[int, ...] | None = None
    prefix_cache_slots: int = 16           # DeltaNet state snapshots for prefix caching (0: off)
    prefix_cache_ram: float = 4.0          # GB of host memory at most for KV of the prefix cache that makes room on the GPU,
                                           # taken as it is needed (0: none)
    speculative: bool = True               # speculative decoding (with the MTP: if the checkpoint has one)
    draft: str = "mtp"                     # what drafts: "mtp" or "dflash2", a model of its own (model/dflash2.py)
    draft_model_dir: str | Path | None = None      # of the latter (None: model_dir + "-Dflash2")
    spec_max_batch: int = 16               # speculate only while at most this many requests run (no gain above 16)
    num_spec_tokens: int = 3               # MTP drafts per request and step at most (MTP applied recursively), 1 to 3;
                                           # fewer when it is unsure (Engine.DRAFT_MIN_P) or many requests run (MAX_DRAFTS)
    spec2_max_batch: int = 8               # more than 1 draft only while at most this many requests run
    prompt_lookup: bool = True             # also draft copies of the request's own text (needs speculative)
    hl_tables: str | Path | None = None    # with one request running, draft with hl-drafter too, in place of these copies
                                           # (engine/hl.py): its table file
    cache_answers: bool = True             # the prefix cache also keeps the state at the end of answers, as decoding
                                           # left it: the next turn starts from there, not from the prompt's end
    vision: bool = True                    # load the vision encoder (0.9 GB of host memory), if the checkpoint has one
    max_image_tokens: int = 4096           # tokens of an image at most (1 for 32 x 32 pixels)
    weight_dtype: str = "w8a8"             # linear layers: w8a8 (int8 weights and activations), int8 (weight-only) or bf16
    kv_cache_dtype: str = "bf16"           # full-attention KV cache: bf16, fp8 (e4m3) or nvfp4 (4 bits)
    gdn_state_dtype: str = "bf16"          # DeltaNet recurrent state storage: bf16 (half memory) or f32
    ngram_dtype: str = "int4"              # n-gram table: int4 (a copy of 11.5 GB on the disk, made at the first start:
                                           # model/ngram_table.py) or bf16 (the checkpoint's)
    draft_head: str = "auto"               # LM head for MTP draft logits: "subset" (the rows of 64K common tokens,
                                           # see draft_head.py; Qwen4's "auto"), "int4" (a 4-bit copy, half the bytes
                                           # of int8), "int8" (a copy, for bf16 weights), "model" (its own) or
                                           # "auto"
    output_vocab: str = "all"              # tokens the model may put out: "all" or "ko-en" (Korean, English, code: the LM
                                           # head has no rows for the rest, see output_vocab.py)


class Engine:
    hl: HLDrafter | None = None

    def __init__(self, config: EngineConfig):
        self.config = config
        if not 0 < config.long_prompt_share <= 1:
            raise ValueError("long_prompt_share must be above 0 and at most 1")
        if config.gpu_memory_utilization is not None and not 0 < config.gpu_memory_utilization <= 1:
            raise ValueError("gpu_memory_utilization must be above 0 and at most 1")
        if not 64 <= config.max_image_tokens <= 16384:      # (the limits in the model's preprocessor_config.json)
            raise ValueError("max_image_tokens must be from 64 to 16384")
        if config.draft not in ("mtp", "dflash2"):
            raise ValueError("draft must be mtp or dflash2")
        self.model_dir = Path(config.model_dir)
        self.model_cfg = load_config(self.model_dir)
        self.model_cls, self.cache_cls = model_classes(self.model_cfg)
        config.vision = config.vision and self.model_cfg.image_token_id is not None
        self.tokenizer = Tokenizer.from_file(str(tokenizer_dir(self.model_dir) / "tokenizer.json"))
        self.output_vocab = OutputVocab.select(self.tokenizer, config.output_vocab, self.model_cfg.vocab_size)
        if self.output_vocab is not None and config.speculative and config.draft_head in ("auto", "subset"):
            self.output_vocab = self.output_vocab.with_front(select_tokens(self.tokenizer, column=self.output_vocab.column))
        # Qwen4's thinking and tool-call markers are special tokens: keep them in the text for the API
        # parser (end-of-sequence tokens never reach the text)
        self.skip_special_tokens = False
        self.user_turn = tuple(self.tokenizer.token_to_id(t) for t in ("<|im_start|>", "user"))
        if config.eos_token_ids is None:
            eos = set(getattr(self.model_cfg, "eos_token_ids", None) or (self.model_cfg.eos_token_id,))
            im_end = self.tokenizer.token_to_id("<|im_end|>")
            if im_end is not None:
                eos.add(im_end)
            config.eos_token_ids = tuple(sorted(eos))
        self._inbox: queue.Queue = queue.Queue()
        self._wake = threading.Event()
        self._ready = threading.Event()
        self._stop = False
        self._thread: threading.Thread | None = None
        self._init_error: BaseException | None = None
        self.stats = {"steps": 0, "prompt_tokens": 0, "generated_tokens": 0, "prefix_cache_hits": 0,
                      "prefix_cache_hit_tokens": 0, "spec_steps": 0, "spec_drafted": 0, "spec_accepted": 0,
                      "spec_accepted_first": 0, "images": 0}

    # ------------------------------------------------------------ public API (any thread)

    def start(self, wait=True):
        self._thread = threading.Thread(target=self._run, name="qwen4-engine", daemon=True)
        self._thread.start()
        if wait:
            self._ready.wait()
            if self._init_error:
                raise RuntimeError(f"engine failed to start: {self._init_error}") from self._init_error

    def shutdown(self):
        self._stop = True
        self._wake.set()
        if self._thread:
            self._thread.join(timeout=10)

    def add_request(self, req: Request):
        for m in req.images:
            if not self.config.vision:
                raise ValueError("this engine takes no images")
            if m.rows * m.cols > self.config.max_image_tokens:
                raise ValueError(f"an image of {m.rows * m.cols} tokens; at most {self.config.max_image_tokens} are possible")
        self._inbox.put(("add", req))
        self._wake.set()

    def abort(self, req: Request):
        req.aborted = True
        self._wake.set()

    def call(self, f):
        """f() on the engine's thread, between two steps: for what must not change under it, such as the prefix cache.
        -> its result"""
        done = Future()
        self._inbox.put(("call", (f, done)))
        self._wake.set()
        return done.result(timeout=60)

    vision = None       # VisionEncoder

    # ------------------------------------------------------------ engine thread

    def _run(self):
        try:
            self._init_gpu()
        except BaseException as e:  # noqa: BLE001
            self._init_error = e
            log.exception("engine init failed")
            self._ready.set()
            return
        self._ready.set()
        done = False                # nothing more to do before the next step?
        while not self._stop:
            self._drain_inbox()
            try:
                if self.running or self.waiting:
                    self.step()
                    done = False
                    continue
                done = done or not self._idle()
            except Exception as e:  # noqa: BLE001
                log.exception("engine step failed")
                for req in list(self.running) + list(self.waiting):
                    self._finish(req, "error", error=f"{type(e).__name__}: {e}")
                done = True
            if done:
                self._wake.wait(timeout=0.5)
                self._wake.clear()

    def _idle(self) -> bool:
        """No requests: up to 5 ms of work for the next ones. KV that only the prefix cache holds goes to host memory, and
        popular experts are copied to the GPU. False if there is nothing left to do."""
        if self._move_idle_blocks():
            return True
        self._share_states()
        self.pool.lend_idle()
        if not hasattr(self.model, "workspace"):
            return False
        self.model.workspace(0)
        return self.model.experts.fill()

    def _init_gpu(self):
        c = self.config
        dev.init()
        t = time.perf_counter()
        extra = {}
        if getattr(self.model_cls, "takes_reserve", False):
            extra["reserve_bytes"], extra["shared_slots"], extra["work_bytes"] = self._plan_offload_model()
            extra["margin_bytes"], extra["limit_bytes"] = self._memory_limits()
            extra["more_shared"], extra["states"] = self._more_blocks, self._states
        if c.speculative and not self._mtp:
            extra["draft_dir"] = c.draft_model_dir or self.model_dir.with_name(self.model_dir.name + "-Dflash2")
        if self.output_vocab is not None:
            extra["output_ids"] = self.output_vocab.ids
            log.info("output vocabulary %s: %d of %d tokens", c.output_vocab, len(self.output_vocab.ids),
                     self.model_cfg.vocab_size)
        self.model = self.model_cls(self.model_dir, self.model_cfg, load_mtp=self._mtp,
                                    weight_dtype=c.weight_dtype, ngram_dtype=c.ngram_dtype, **extra)
        c.speculative = c.speculative and (self.model.has_mtp or self.model.draft is not None)
        mc = self.model_cfg
        if c.vision:
            self.vision = VisionEncoder(self.model_dir, self.model.w.st)
        slot_bytes = self.cache_cls.bytes_per_slot(mc, c.gdn_state_dtype)
        block_bytes = self.cache_cls.bytes_per_block(mc, c.block_size, mtp=self._mtp, kv_dtype=c.kv_cache_dtype)
        if extra.get("shared_slots"):
            c.num_kv_blocks = self.model.experts.shared
        dev.trim()   # load-time temporaries, see dev.trim
        self.draft_head = self._make_draft_head(slot_bytes) if c.speculative else None
        if c.speculative and c.hl_tables:
            self.hl = HLDrafter(c.hl_tables, self.model_dir, c.draft)
        if c.num_kv_blocks is None:
            c.num_kv_blocks = min(max(16, int(self._kv_budget(slot_bytes) // block_bytes)),
                                  c.max_num_seqs * -(-c.max_model_len // c.block_size))
        # Free slots also take copies of states: for a step, of requests that verify drafts, and those of _copy_states
        self.free_slots = deque(range(c.max_num_seqs))
        # (as many as planned, also if the model turned out to have no MTP)
        self.spare_slots = list(range(c.max_num_seqs, self._states[0] or c.max_num_seqs + self._extra_slots()))   # only for copies
        self._lent_states: list[int] = []         # those that hold experts now
        self.copies: dict[int, Request] = {}      # slot -> the request whose state _copy_states put there
        self._contexts = {}                       # (see _keep_context)
        self.cache = self.cache_cls(mc, c.max_num_seqs + len(self.spare_slots), c.num_kv_blocks, c.block_size,
                                    mtp=self._mtp,
                                    ssm_dtype=c.gdn_state_dtype, kv_dtype=c.kv_cache_dtype,
                                    **({"experts": self.model.experts} if extra.get("shared_slots") else {}),
                                    **({"states_in": self.model.experts} if self._states[0] else {}),
                                    **({"host_blocks": c.num_host_kv_blocks} if c.num_host_kv_blocks else {}))
        log.info("model loaded in %.1f s", time.perf_counter() - t)
        log.info("KV cache: %d tokens, %.2f GB (%d blocks of %d)", c.num_kv_blocks * c.block_size,
                 c.num_kv_blocks * block_bytes / 1e9, c.num_kv_blocks, c.block_size)
        log.info("DeltaNet states: %d slots, %.2f GB", self.cache.num_slots, self.cache.num_slots * slot_bytes / 1e9)
        # A request longer than the pool could never be scheduled: cap the context length so the API
        # rejects it up front (400 context_length_exceeded) and /v1/models reports the real limit.
        self.requested_max_model_len = c.max_model_len
        fitted = fit_max_model_len(c.max_model_len, c.num_kv_blocks + c.num_host_kv_blocks, c.block_size)
        if fitted < c.max_model_len:
            log.warning("KV cache holds only %d tokens, less than --max-model-len %d: capping the context "
                        "length at %d. To make room, try: %s", fitted, c.max_model_len, fitted,
                        ", ".join(kv_room_hints(c)))
            c.max_model_len = fitted
        lending = bool(extra.get("shared_slots"))
        self.pool = LendingPool(c.num_kv_blocks, self.model.experts) if lending else BlockPool(c.num_kv_blocks)
        if c.num_host_kv_blocks:
            self.pool = TieredPool(self.pool, c.num_host_kv_blocks)
        ram = c.prefix_cache_ram > 0 and not c.num_host_kv_blocks       # (TieredPool: the KV is in host memory already)
        self.prefix = (PrefixCache(mc, self.cache, self.pool, c.prefix_cache_slots, c.block_size,
                                   HostBlocks(self.cache.regions(), int(c.prefix_cache_ram * 1e9)) if ram else None)
                       if c.prefix_cache_slots > 0 else None)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self._warmup()
        if hasattr(self.model, "workspace"):
            self.model.workspace(0)
            self.model.experts.popular[:] = 0       # (the warm-up's prompts are no text)
        self._share_states()
        self.pool.lend_idle()     # only now: the warm-up uses free blocks without allocating them

    @property
    def _mtp(self) -> bool:
        """Does the checkpoint's MTP layer draft?"""
        return self.config.speculative and self.config.draft == "mtp"

    def _memory_limits(self) -> tuple[int, int | None]:
        """GPU memory to leave to other programs out of what is free, and the most to use in all (None: the rest)."""
        share, (_, total) = self.config.gpu_memory_utilization, self._mem_info()
        margin = float(os.environ.get("SERVE_GPU_MARGIN_GB", "0.3")) * 2**30
        return int(margin), None if share is None else int(share * total)

    output_vocab: OutputVocab | None = None     # None: every token
    MORE_KV_BLOCKS = 2048       # 131,072 tokens
    _more_blocks = 0, 0         # up to so many instead of num_kv_blocks if there is room, and bytes each (more_shared)
    _states = 0, 0              # state slots that share their memory with expert slots, and how many each (_share_states)

    def _plan_offload_model(self) -> tuple[int, int, int]:
        """For a model that keeps weights in host memory and caches what it can on the GPU (Qwen4):
        fix the KV cache and state slots up front, and return the GPU memory the model must leave
        free for them and the activations; it fills the rest with its weight cache. Second result: the
        slots of that cache that KV blocks share (one each; 0: the KV cache has its own memory). Third: bytes
        of that cache that a prefill step's activations use (see _lend_workspace)."""
        c, mc = self.config, self.model_cfg
        c.max_model_len = min(c.max_model_len, self.model_cls.context_limit(mc))
        cap = getattr(self.model_cls, "spec_max_batch", None)   # where speculation stops paying off
        if cap is not None:
            c.spec_max_batch, c.spec2_max_batch = min(c.spec_max_batch, cap), min(c.spec2_max_batch, cap)
        c.prefix_cache_slots = 0 if not getattr(self.model_cls, "prefix_cache", True) else c.prefix_cache_slots
        slot_bytes = self.cache_cls.bytes_per_slot(mc, c.gdn_state_dtype)
        block_bytes = self.cache_cls.bytes_per_block(mc, c.block_size, mtp=self._mtp, kv_dtype=c.kv_cache_dtype)
        given = c.num_kv_blocks is not None
        if not given:
            # a shared pool (requests are preempted when it runs out): one request of the full context,
            # or 2048 tokens for every slot, whichever is more; the rest of the GPU caches experts
            c.num_kv_blocks = -(-max(min(c.max_model_len, 32768) if c.kv_offload else c.max_model_len,
                                     c.max_num_seqs * 2048) // c.block_size)
        c.num_kv_blocks = min(c.num_kv_blocks, c.max_num_seqs * -(-c.max_model_len // c.block_size))
        if c.kv_offload and c.max_model_len > c.num_kv_blocks * c.block_size:
            c.num_host_kv_blocks = -(-c.max_model_len // c.block_size)     # a long request is there as a whole
        layout = self.cache_cls.shared_layout(mc, c.block_size, self._mtp, c.kv_cache_dtype)
        if layout is not None:
            block_bytes = layout[1]     # what does not fit into the shared slot
            if not given and not c.kv_offload:      # blocks that nobody uses hold experts
                self._more_blocks = self.MORE_KV_BLOCKS, block_bytes
        states = self.cache_cls.state_layout(mc, c.gdn_state_dtype)
        if states is not None:      # as the blocks: what is not in the expert slots
            self._states = c.max_num_seqs + self._extra_slots(), states[1]
            slot_bytes -= self.cache_cls.recurrent_bytes(mc, c.gdn_state_dtype)
        # work: activations of a prefill chunk (its peak is in the MTP pass over it). workspace: graphs, small
        # buffers. Fitted to the worst mixes tried with chunks of 1024, 4096 and 8192 tokens: everything fit
        # into the work slots, and about the margin stayed free.
        workspace = 0.1 * 2**30
        need = lambda n: self.model_cls.context_workspace(mc, n, c.max_num_batched_tokens)
        work = c.max_num_batched_tokens * 170_000 + max(0, need(c.max_model_len) - need(32768))   # (fitted with 32K)
        if c.vision:                 # (with the usual chunks of 4096 tokens it is less than those take)
            work = max(work, VisionEncoder.workspace(c.max_image_tokens))
        self._work = work
        if c.num_host_kv_blocks:     # (a prompt of 510K tokens left 190 MiB free without the 0.25 GiB)
            workspace += 0.25 * 2**30 + self.model_cls.host_tier_bytes(mc, c.block_size, self._mtp,
                                                                       c.num_host_kv_blocks, c.kv_cache_dtype)
        if c.draft_head == "auto":   # a full int4 copy's memory serves better as weight cache (8 requests:
            c.draft_head = "subset"  # 194 vs 183 tok/s without it); the subset takes half of that
        spec = 0
        if c.speculative:   # verify backups, and an int4 draft head made after the model (_make_draft_head)
            spec = self.model_cls.decode_tokens * self.cache_cls.bytes_per_backup(mc)
            if c.draft_head == "int4":
                rows = mc.vocab_size if self.output_vocab is None else len(self.output_vocab.ids)
                spec += rows * mc.hidden_size // 2 + (mc.hidden_size // gemm.G4) * rows * 4
            elif c.draft_head == "subset" and not (self.output_vocab and self.output_vocab.front):   # at most: rows as in the model's head
                spec += SUBSET_TOKENS * mc.hidden_size * (2 if c.weight_dtype == "bf16" else 1.04)
        return int(workspace + (c.max_num_seqs + self._extra_slots()) * slot_bytes
                   + c.num_kv_blocks * block_bytes + spec), c.num_kv_blocks if layout is not None else 0, int(work)

    def _lend_workspace(self, plan):
        """Memory for the activations of this step's prefill tokens, taken from the expert cache. Steps without any
        give it back: between prompts it holds 6% more experts."""
        if not hasattr(self.model, "workspace"):
            return
        n = sum(n for r, n in plan if n > 1 and not r.verify)
        groups = self._image_groups(self._new_images(plan))
        image = max((VisionEncoder.workspace(sum(map(self._image_room, g))) for g in groups), default=0)
        long = any(r.num_cached + n > 32768 for r, n in plan)       # the selection's memory grows with the context
        share = (n + 100) / self.config.max_num_batched_tokens
        self.model.workspace(0 if n == 0 and not image else 1 if long else min(1, max(share, image / self._work)))

    def _share_states(self):
        """Between steps: state slots that the requests there are cannot need hold experts. Those with a copy stay."""
        if not self._states[0]:
            return
        lent, total = self._lent_states, self._states[0]
        want = min(total, max(1, len(self.running) + len(self.waiting)) * self._slots_each())
        n = total - len(lent) - want
        if n < 0:           # (those that requests can start in first)
            lent.sort()
            back, self._lent_states = lent[:-n], lent[-n:]
            self.model.experts.reclaim_states(back)
            most = self.config.max_num_seqs
            self.free_slots.extend(s for s in back if s < most)
            self.spare_slots.extend(s for s in back if s >= most)
        elif n > 0:
            idle = [s for s in (*self.spare_slots, *self.free_slots) if s not in self.copies][:n]
            if idle:
                for s in idle:
                    (self.spare_slots if s in self.spare_slots else self.free_slots).remove(s)
                self.model.experts.lend_states(idle)
                lent += idle

    def _kv_budget(self, slot_bytes: int) -> float:
        """Bytes of free GPU memory the KV cache may take."""
        c = self.config
        free, total = self._mem_info()
        workspace = 1.5 * 2**30 + c.max_num_batched_tokens * 200_000  # activations + logits
        return (free - (1 - (c.gpu_memory_utilization or 0.90)) * total - workspace
                - (c.max_num_seqs + self._extra_slots()) * slot_bytes)

    # "auto" makes the int4 draft head copy only if it takes at most this share of the KV cache memory
    # (4B: ~5%, ~1.3x faster MTP; 9B: ~33% of its much smaller cache, so it keeps the model's head)
    AUTO_DRAFT_HEAD_KV_SHARE = 0.10

    def _make_draft_head(self, slot_bytes: int):
        """LM head for MTP draft logits, or None for the model's own. Drafts are verified, so the head
        need not be exact: a 4-bit copy reads half the bytes of the int8 head (~0.85 vs ~1.65 ms on
        the 248K-token vocabulary) at about the same acceptance."""
        c, head = self.config, self.model.w.lm_head
        mode = c.draft_head
        if mode == "auto":
            N, K = head.shape
            copy_bytes = N * K // 2 + (K // gemm.G4) * N * 4
            budget = self._kv_budget(slot_bytes) if c.num_kv_blocks is None else float("inf")
            mode = "int4" if copy_bytes <= self.AUTO_DRAFT_HEAD_KV_SHARE * budget else "model"
            log.info("draft head: %s (an int4 copy takes %.2f GB, %.0f%% of the KV cache memory)", mode,
                     copy_bytes / 1e9, 100 * copy_bytes / max(budget, 1))
        if mode == "subset":
            vocab = self.output_vocab
            if vocab is not None:       # its rows are the first ones of the model's head
                return SubsetHead(first_rows(head, vocab.front), vocab.ids[: vocab.front], self.model_cfg.vocab_size)
            ids = select_tokens(self.tokenizer)
            sub = SubsetHead(take_rows(head, ids), ids, head.shape[0])
            dev.trim()
            return sub
        if mode == "int4":
            q = gemm.Q4Weight.quantize(head)
            dev.sync()
            dev.trim()   # the transient bf16 copy of an int8 head
            return q
        if mode == "int8" and c.weight_dtype == "bf16":   # an int8 model's head is int8 already
            return gemm.QWeight.quantize(head)
        return None

    @staticmethod
    def _mem_info():
        from cuda.bindings import driver
        err, free, total = driver.cuMemGetInfo()
        return free, total

    def _warmup(self):
        """Compile every kernel variant once (prefill, decode, sampling with filters)."""
        t = time.perf_counter()
        if hasattr(self.model, "workspace"):
            self.model.workspace(1)
        if self.vision is not None:
            self.vision.warmup()
        slot, spare = [*self.free_slots, *self.spare_slots, -1][:2]
        blocks = list(self.pool.free)[:4]
        self.cache.reset_slot(slot)
        pre = self.model.step(ForwardBatch([SeqInput(list(range(100, 170)), 0, slot, blocks)],
                                           self.config.block_size), self.cache)
        lg = pre.logits
        self.model.forward(ForwardBatch([SeqInput([5], 70, slot, blocks)], self.config.block_size), self.cache)
        if spare >= 0:      # a few prompt tokens beside a request that decodes, together more than 8
            prompt = SeqInput(list(range(100, 109)), 0, spare, blocks[-1:])
            self.model.forward(ForwardBatch([SeqInput([5], 71, slot, blocks), prompt], self.config.block_size), self.cache)
            self.cache.reset_slot(spare)
        P = lg.shape[0]
        out = DT.empty((P,), "i32")
        for temp, top_p, top_k in [(0.0, 1.0, 0), (0.7, 0.9, 20)]:
            sampling.sample(lg, _padded([temp], np.float32, P), _padded([top_p], np.float32, P),
                            _padded([top_k], np.int32, P), _padded([1], np.int32, P), out, n_rows=1)
        sampling.apply_penalties(lg, _padded([1], np.int32), _padded([1], np.int32), _padded([0], np.int32),
                                 _padded([0.1], np.float32, P), _padded([0.1], np.float32, P))
        sampling.logprobs(lg, out, 1, DT.empty((P,), "f32"), DT.empty((P, sampling.TOP_COLS), "i32"),
                          DT.empty((P, sampling.TOP_COLS), "f32"), n_rows=1)
        if self.config.speculative:
            bs = self.config.block_size
            for toks in ([5, 6], [5, 6, 7], [5, 6, 7, 8])[: self.config.num_spec_tokens]:
                res = self.model.step(ForwardBatch([SeqInput(toks, 71, slot, blocks, decode=True, spare=spare,
                                                             logit_rows=len(toks))], bs), self.cache)
                self.model.rollback(self.cache, res, [(slot, len(toks) - 1, slot)])
        if self._mtp:
            # hidden rows come from the 70-token prefill: a verify step's result has only 16 rows, and
            # reading past them filled the MTP's KV blocks with NaN, which the first request then got
            for toks, start, decode in [(list(range(101, 171)), 0, None), ([6], 71, None), ([6, 7], 71, True)]:
                n = len(toks)
                for head, ids in {id(h): (h, i) for h, i in (self._head_for([]), (None, self._output_ids))}.values():
                    mres = self.model.mtp_step(ForwardBatch([SeqInput(toks, start, slot, blocks, decode=decode)], bs),
                                               self.cache, pre.hidden, _padded(list(range(n)), np.int32), head)
                    self._greedy_p(mres.logits, 1, ids)
        self._warmup_sizes(slot, spare)
        if self.config.speculative and not self._mtp:
            self.model.draft.capture()
            for head, ids in {id(h): (h, i) for h, i in (self._head_for([]), (None, self._output_ids))}.values():
                self.model.draft.finish(self.model.draft.start([(0, 0, 30, 5)], 7, self._full(head), ids))
        dev.sync()
        self.cache.reset_slot(slot)
        log.info("warmed up in %.1f s", time.perf_counter() - t)

    # Kernels have variants for ranges of tokens per step. The longest also takes the sparse attention path
    # (from about 2050 tokens on), with both kernels for prefill.
    WARMUP_TOKENS = (30, 60, 100, 200, 300, 600, 2400)

    def _warmup_sizes(self, slot: int, spare: int):
        """A prompt of each size as real requests run it: prefill (with a state snapshot), MTP pass, one-token and
        verify steps. New code compiles its kernels here (once: cuTile keeps them on disk) instead of in the
        first requests, which waited up to 8 s. Always from position 0: nothing reads KV that was not written."""
        c, bs = self.config, self.config.block_size
        free = list(self.pool.free)
        most = min(c.max_model_len - 8, c.max_num_batched_tokens, (len(free) - 1) * bs)
        for n in sorted({min(n, most) for n in self.WARMUP_TOKENS}):
            self.cache.reset_slot(slot)
            ids, blocks = [100 + i % 5000 for i in range(n + 8)], free[: n // bs + 1]
            snap = (0, n // bs * bs) if self.prefix is not None and n >= bs else None
            step = lambda toks, pos, **kw: self.model.step(ForwardBatch([SeqInput(toks, pos, slot, blocks, **kw)], bs),
                                                           self.cache, snapshots=self.prefix.snapshots if snap else None)
            res = step(ids[:n], 0, snapshot=snap)
            if c.speculative and not self._mtp:
                self.model.draft.store(res.context, range(n), range(n), [0] * n)
            if self._mtp:
                for head in {id(h): h for h in (self._head_for([])[0], None)}.values():
                    self.model.mtp_step(ForwardBatch([SeqInput(ids[1 : n + 1], 0, slot, blocks)], bs), self.cache,
                                        res.hidden, _padded(list(range(n)), np.int32), head)
            if (n + 4 - 1) // bs < len(blocks):
                step(ids[n : n + 1], n)
                if c.speculative:
                    res = step(ids[n + 1 : n + 3], n + 1, decode=True, logit_rows=2, spare=spare)
                    self.model.rollback(self.cache, res, [(slot, 1, slot)])

    def _slots_each(self) -> int:
        """State slots that a request can use: its own, one to verify drafts with, and one for _copy_states."""
        c = self.config
        return 1 + c.speculative + (c.prefix_cache_slots > 0 and c.cache_answers)

    def _extra_slots(self) -> int:
        """State slots beyond max_num_seqs, so that spec_max_batch requests find a free one each to verify drafts with,
        and at least one request another for _copy_states."""
        c = self.config
        drafting = 2 * min(c.spec_max_batch, c.max_num_seqs) * c.speculative
        return max(self._slots_each(), drafting, c.max_num_seqs) - c.max_num_seqs

    def _drain_inbox(self):
        while True:
            try:
                kind, req = self._inbox.get_nowait()
            except queue.Empty:
                break
            if kind == "add":
                req.detok = IncrementalDetokenizer(self.tokenizer, req.params.stop, self.skip_special_tokens)
                self._find_shared_prefix(req)
                self.waiting.append(req)
            elif kind == "call":
                f, done = req
                try:
                    done.set_result(f())
                except Exception as e:  # noqa: BLE001
                    done.set_exception(e)
        for req in [r for r in self.waiting if r.aborted]:
            self.waiting.remove(req)
            self._finish(req, "abort")
        for req in [r for r in self.running if r.aborted]:
            self._finish(req, "abort")

    # ------------------------------------------------------------ scheduling

    # Shorter system prompts are not worth a snapshot row and the extra prefill step that writes it.
    MIN_SHARED_TOKENS = 256

    def _find_shared_prefix(self, req: Request):
        """Set req.shared_pos: the end of the whole blocks before the first user turn, i.e. of the system
        prompt and tools, which other conversations are likely to start with too."""
        if self.prefix is None:
            return
        ids, (start, user), bs = req.prompt_ids, self.user_turn, self.config.block_size
        end = next((i for i in range(len(ids) - 1) if ids[i] == start and ids[i + 1] == user), 0)
        pos = end // bs * bs
        if pos >= self.MIN_SHARED_TOKENS:
            req.shared_pos = pos

    def _found(self, req: Request):
        """The prefix cache's entry that a request can start from, or None."""
        return self.prefix.lookup(req.keys(self.config.block_size), req.num_tokens) if self.prefix is not None else None

    def _left(self, req: Request) -> int:
        """Tokens that a request has to compute before its next one."""
        found = self._found(req) if req.status == Status.WAITING else None
        return req.num_tokens - (found.pos if found is not None else req.num_cached)

    def _pending(self, req: Request) -> bool:
        """Is a running request about to cache a beginning that req has as well (a system prompt, a document, the whole
        prompt), and more of it than is there now? Then req waits for that entry instead of computing the same tokens in
        the same steps."""
        bs = self.config.block_size
        for r in self.running if self.prefix is not None else ():
            if r.snap_points:
                both = min(common_blocks(req.keys(bs), r.keys(bs)) * bs, req.num_tokens - 1)
                point = max((q for q in r.snap_points if q <= both), default=0)
                if point >= self.MIN_SHARED_TOKENS and point - (req.num_tokens - self._left(req)) >= self.MIN_SHARED_TOKENS:
                    return True
        return False

    SNAP_EVERY = 4096       # tokens of a long prompt from one snapshot to the next, about

    def _snap_points(self, req: Request) -> list[int]:
        """Where to take snapshots of a request's state, beyond what it found in the cache: at the end of the system prompt
        and of the prompt, and at regular distances in between, for another question about the same document. The state is
        rounded at each of them, so they depend on the prompt alone: a request that starts from an entry computes the same
        as one that finds none.

        But the second prompt with a long beginning in common has one where it parts from the first, for the next ones (with
        cache_answers: this one depends on what is in the cache)."""
        c, bs, system = self.config, self.config.block_size, req.shared_pos
        end = req.prompt_end(bs)
        # Whole steps that leave a block's worth of tokens to requests that decode: steps a few tokens shorter than the
        # distance would need another one to get to each snapshot
        step = max(bs, (c.max_num_batched_tokens - bs) // bs * bs)
        every = step * max(1, round(self.SNAP_EVERY / step))
        points = {system, end, *range(every, system, every), *range(system + every, end, every)}
        fork = min(end, self.prefix.parting(req.keys(bs))) if c.cache_answers else 0
        req.fork_pos = fork if fork - req.num_cached >= self.MIN_SHARED_TOKENS else 0
        if req.fork_pos:
            points.add(fork)
            if fork < end <= fork + self.prefix.CHEAP:      # one step instead of two
                points.remove(end)
        return [q for q in sorted(points) if q > req.num_cached]

    @staticmethod
    def _chunk(req: Request, n: int) -> int:
        """Prefill n tokens next, or fewer: a step stops at a snapshot point that has another one after
        it (a step writes one snapshot per sequence). A request that reuses the entry later starts
        its chunks there too, so it computes the same as the one that made it."""
        if len(req.snap_points) > 1:
            n = min(n, req.snap_points[0] - req.num_cached)
        return n

    def _blocks_needed(self, req: Request, upto: int) -> int:
        return max(0, -(-upto // self.config.block_size) - len(req.blocks))

    def _grow(self, req: Request, upto: int, reserve: int = 0) -> bool:
        """Give req blocks up to position `upto`, keeping `reserve` blocks free (evicts cache entries). Between the layers of
        a prefill step there are none to be had: they may hold experts that it uses."""
        need = self._blocks_needed(req, upto)
        if self._between:
            return need == 0
        if need + reserve > len(self.pool):
            c, held = self.config, {b for r in (*self.running, req) for b in r.blocks}
            if self.prefix is None or need + reserve > c.num_kv_blocks + c.num_host_kv_blocks - len(held):
                return False        # (not even with an empty cache)
            while need + reserve > len(self.pool):
                if not self.prefix.free_blocks():
                    return False
        # (more than half of the GPU's blocks)
        long = 2 * req.num_tokens > self.config.num_kv_blocks * self.config.block_size
        req.blocks.extend(self.pool.alloc(need, long))
        return True

    def _release(self, req: Request):
        if req.slot >= 0:
            self.free_slots.append(req.slot)
            req.slot = -1
        if self.copies.get(req.copy_slot) is req:
            del self.copies[req.copy_slot]
        self.pool.decref(req.blocks)
        self._contexts.pop(req.id, None)
        req.blocks = []
        req.num_cached = 0
        req.snap_points = []
        req.drafts = []

    def _preempt(self, victim: Request):
        """Stop a running request to make room for others. Later it goes on from what the prefix cache has: the state at the
        end of the last whole block, if there is a copy of it. The rest of prompt and output is computed again."""
        log.warning("preempting request %d (%d tokens)", victim.id, victim.num_tokens)
        self._keep_answer(victim)
        self.running.remove(victim)
        self._release(victim)
        victim.status = Status.WAITING
        self.waiting.appendleft(victim)

    # State of _schedule for long prompts
    _long_at = 0.0                      # when the next chunk of one is due
    _long_step = False                  # does this step have such a chunk?
    _oldest_next = True                 # whose turn it is, see _long_chunk
    _blocked: Request | None = None     # the oldest one that found no slot or blocks to start

    def _is_long(self, req: Request) -> bool:
        """Does req have more to compute than fits into a step?"""
        most = self.config.max_num_batched_tokens
        return req.num_tokens - req.num_cached > most and self._left(req) > most    # (few get to the lookup)

    def _num_active(self) -> int:
        """Running requests without those in the middle of a long prompt, or of a prefill step, which do not decode soon."""
        return sum(not self._is_long(r) and r not in self._prompts for r in self.running)

    MAX_DRAFTS = 8      # the MTP's or the draft model's for a step, all requests together

    def _max_drafts(self) -> int:
        """Drafts per request with as many requests running as now (0: none). With 3 to 5 requests one draft more
        or less for each changed the speed by less than 3%."""
        c, active = self.config, max(1, self._num_active())
        if not c.speculative or active > c.spec_max_batch:
            return 0
        most = c.num_spec_tokens if self._mtp else self.model.draft.most
        return min(most if active <= c.spec2_max_batch else 1, self.MAX_DRAFTS // active)

    def _room(self) -> int:
        """Drafts per request that fit into a decode step."""
        return max(0, self.model_cls.decode_tokens // max(1, self._num_active()) - 1)

    def _prompt_blocks(self) -> int:
        """Blocks the running requests still need for their prompts."""
        return sum(self._blocks_needed(r, r.num_tokens) for r in self.running)

    def _stuck(self, req: Request) -> bool:
        """Can a waiting long prompt not start before some older request ends, whatever happens to younger ones?"""
        c = self.config
        older = [r for r in self.running if r.arrival < req.arrival]
        held = len({b for r in older for b in r.blocks}) + sum(self._blocks_needed(r, r.num_tokens) for r in older)
        return held + len(older) + self._blocks_needed(req, req.num_tokens) > c.num_kv_blocks + c.num_host_kv_blocks

    def _make_room(self, req: Request, n: int, plan: list) -> bool:
        """Blocks for the next n tokens of a running request, taken from younger ones if necessary."""
        while not self._grow(req, req.num_cached + n):
            planned = [p for p, _ in plan]
            victims = [r for r in self.running if r.arrival > req.arrival and r not in planned]
            if victims:
                self._preempt(max(victims, key=lambda r: r.arrival))
                continue
            if not (planned and self._is_long(req)):    # (a long prompt may have to wait for this step's requests)
                self._preempt(req)      # could not even fit itself
            return False
        return True

    def _admit(self, req: Request, budget: int) -> int:
        """Start a waiting request if there are blocks for its prompt, besides those that running prompts will
        need. Returns the tokens to compute in this step (0: not started)."""
        bs = self.config.block_size
        hit = self._found(req)
        if self.prefix is not None:   # keep a system prompt in use, also when a longer entry is hit
            self.prefix.touch(req.keys(bs), req.shared_pos)
        if hit is not None:  # share the cached prefix's KV blocks (state is copied once admitted)
            req.blocks = self.prefix.pin(hit)
            req.num_cached, req.cached_tokens = hit.pos, min(hit.pos, len(req.prompt_ids))
        if self.prefix is not None:
            req.snap_points = self._snap_points(req)
        n = self._chunk(req, min(req.num_tokens - req.num_cached, budget))
        # keep a block per running seq for decode growth
        rest = self._blocks_needed(req, req.num_tokens) - self._blocks_needed(req, req.num_cached + n)
        reserve = len(self.running) + self._prompt_blocks() + rest
        if (self._is_long(req) and self._stuck(req)) or not self._grow(req, req.num_cached + n, reserve):
            if hit is not None:
                self.prefix.unpin(hit)
            self._release(req)       # (the slot was never taken)
            req.cached_tokens = 0
            return 0
        self.waiting.remove(req)
        req.verify = 0
        req.slot = min(self.free_slots, key=self.copies.__contains__)      # rather one without a copy
        self.free_slots.remove(req.slot)
        self.copies.pop(req.slot, None)
        if hit is None:
            self.cache.reset_slot(req.slot)
        else:
            self.prefix.fetch(hit, req.blocks)
            self.prefix.load(hit, req.slot, req.ids(hit.pos - bs, hit.pos))
            if not req.output_ids:      # (else it is the same request again, see _preempt)
                self.prefix.learn(hit, req.num_tokens, not req.fork_pos)
        req.status = Status.RUNNING
        self.running.append(req)
        return n

    def _schedule(self) -> list[tuple[Request, int]]:
        """[(request, tokens)] of the next step: every decode, then prompts in order of arrival.

        A prompt that takes several steps ("long") would hold up everything else: the steps of a 480K prompt
        take 5 s each, and other requests would get a token in each, or not even start. So after a step with a
        chunk of a long prompt, steps without one follow for as long as that one took (long_prompt_share), if
        there is anything else to compute."""
        c = self.config
        budget = c.max_num_batched_tokens
        plan: list[tuple[Request, int]] = []
        decoding = any(r.num_tokens - r.num_cached == 1 for r in self.running)
        prefill_budget = c.decode_prefill_tokens if decoding and c.decode_prefill_tokens > 0 else budget
        long_due = time.monotonic() >= self._long_at
        # a long prompt whose turn it is gets at least half of the step
        kept = prefill_budget // 2 if long_due and any(map(self._is_long, (*self.running, *self.waiting))) else 0
        # 1) running sequences, oldest first: decode (1 token) or finish the prompt
        for req in sorted(self.running, key=lambda r: r.arrival):
            if req not in self.running or budget <= 0 or self._is_long(req):
                continue
            remaining = req.num_tokens - req.num_cached
            req.verify = self._num_verify(req, budget - 1) if remaining == 1 else 0
            if req.verify and not self._grow(req, req.num_cached + 1 + req.verify):
                req.verify = 0       # drafts are not worth taking blocks from another request
            if req.verify:
                n = 1 + req.verify
            else:
                if remaining == 1:
                    n = 1
                elif prefill_budget <= kept:
                    continue
                else:
                    n = self._chunk(req, min(remaining, budget, prefill_budget - kept))
            if self._make_room(req, n, plan):
                plan.append((req, n))
                budget -= n
                if remaining > 1:
                    prefill_budget -= n
        # 2) admit waiting requests while slots, blocks and budget allow
        full = False
        for req in list(self.waiting):
            if not self.free_slots or min(budget, prefill_budget - kept) <= 0:
                break
            if self._is_long(req):
                if self._blocked is req and not self._stuck(req):
                    full = True      # it waits for the slot or blocks that younger requests would take
                    break
                continue
            if self._pending(req):
                continue
            n = self._admit(req, min(budget, prefill_budget - kept))
            if n == 0:
                full = True
                break
            plan.append((req, n))
            budget -= n
            prefill_budget -= n
        # 3) a chunk of a long prompt
        self._long_step = False
        budget = min(budget, prefill_budget)
        if budget > 0 and (long_due or not plan):
            n = self._long_chunk(budget, plan, admit=not full or self._blocked is not None)
            self._long_step = n > 0
        return plan

    def _long_chunk(self, budget: int, plan: list, admit: bool) -> int:
        """Add a chunk of one long prompt to the plan (admit: waiting ones may start): in turns of the oldest one,
        so that it never waits for ever, and of the one with the least left to compute."""
        left = {r.id: (self._left(r), r) for r in self.running if self._is_long(r)}
        for r in self.waiting if admit and self.free_slots else ():
            if self._is_long(r) and not self._pending(r):
                left[r.id] = self._left(r), r
        self._blocked = None
        if not self.free_slots:
            self._blocked = min(filter(self._is_long, self.waiting), key=lambda r: r.arrival, default=None)
        while left:
            oldest = min(left.values(), key=lambda x: x[1].arrival)
            _, req = oldest if self._oldest_next else min(left.values(), key=lambda x: (x[0], x[1].arrival))
            del left[req.id]
            if req in self.waiting:
                n = self._admit(req, budget)
                if n == 0 and (self._blocked is None or req.arrival < self._blocked.arrival):
                    self._blocked = req
            else:
                req.verify = 0
                n = self._chunk(req, budget)
                n = n if self._make_room(req, n, plan) else 0
            if n:
                plan.append((req, n))
                self._oldest_next = not self._oldest_next
                return n
        return 0

    # ------------------------------------------------------------ step

    @staticmethod
    def _seq(r: Request, tokens: list[int], start: int, ahead: int = 0, **kw) -> SeqInput:
        """SeqInput for tokens at cache positions [start, start + len(tokens)). ahead: the tokens are those of so many
        positions later (the MTP's input)."""
        embeds, first = [], start + ahead
        for m in r.images:
            a, b = max(m.start, first), min(m.end, first + len(tokens))
            if a < b:
                embeds.append((a - first, m.image.embeds[a - m.start : b - m.start]))
        return SeqInput(tokens, start, r.slot, r.blocks, rope=r.rope, embeds=embeds, **kw)

    @staticmethod
    def _new_images(plan) -> list:
        """The images, not encoded yet, whose embeddings a step needs: of its tokens, and of the one after them (for the MTP)."""
        out = {}
        for r, n in plan:
            for m in r.images:
                if m.image.embeds is None and m.start <= r.num_cached + n and r.num_cached < m.end:
                    out[id(m.image)] = m
        return list(out.values())

    @staticmethod
    def _image_room(m) -> int:
        """Tokens of an image, as the encoder pads them."""
        return -(-m.rows * m.cols // 16) * 16

    def _image_groups(self, images: list) -> list[list]:
        """Images that the encoder takes together: no more tokens than the largest image may have, for which there is memory."""
        groups, room = [], 0
        for m in images:
            if not groups or self._image_room(m) > room:
                groups.append([])
                room = max(self.config.max_image_tokens, self._image_room(m))
            groups[-1].append(m)
            room -= self._image_room(m)
        return groups

    def _encode(self, images: list):
        """Run the vision encoder; requests that decode go on between its layers."""
        for group in self._image_groups(images):
            start, decoded = time.monotonic(), self._decode_time
            for m, embeds in zip(group, self.vision.encode([m.image.pixels for m in group], between=self._decode_between)):
                m.image.embeds, m.image.pixels = embeds, None
            self.stats["images"] += len(group)
            log.debug("encoded images of %s tokens in %.2f s, and %.2f s of decode steps",
                      ", ".join(f"{m.rows} x {m.cols}" for m in group),
                      time.monotonic() - start - self._decode_time + decoded, self._decode_time - decoded)

    def step(self):
        start, self._decode_time = time.monotonic(), 0.0
        self._step()
        if self._long_step:         # what the prompts took, less what the others had of their share already
            now, share = time.monotonic(), self.config.long_prompt_share
            self._long_at = now + (now - start - self._decode_time) * (1 / share - 1) - self._decode_time

    # KV that only the prefix cache holds takes slots from the expert cache. With more than IDLE_BLOCKS on the GPU it goes to
    # host memory, up to MOVE_BLOCKS per step (53 MB, 4 ms), and comes back when a request goes on from it (18,000
    # tokens: 45 ms).
    IDLE_BLOCKS, MOVE_BLOCKS = 512, 32

    def _move_idle_blocks(self) -> bool:
        used = self.config.num_kv_blocks - len(self.pool)
        if used <= self.IDLE_BLOCKS or self.prefix is None or self.prefix.host is None:
            return False
        used -= len({b for r in self.running for b in r.blocks})
        return used > self.IDLE_BLOCKS and self.prefix.free_blocks(self.MOVE_BLOCKS)

    def _step(self):
        self._move_idle_blocks()
        self._share_states()
        self.pool.lend_idle()
        plan = self._schedule()
        if not plan:
            if self.waiting and not self.running:
                req = self.waiting.popleft()
                kv_tokens = (self.config.num_kv_blocks + self.config.num_host_kv_blocks) * self.config.block_size
                self._finish(req, "error", error=f"request does not fit in the KV cache ({req.num_tokens} "
                                                 f"tokens; the cache holds {kv_tokens})")
            return
        self._lend_workspace(plan)
        # (the last token of a prompt that ends with an image not encoded yet is no decode step)
        decodes = [(r, n) for r, n in plan if r.num_tokens - r.num_cached == 1 and not self._new_images([(r, n)])]
        prompts = [p for p in plan if p not in decodes]
        most = self.model_cls.decode_tokens
        images, between = self._new_images(plan), self._decode_between
        if sum(n for _, n in decodes) > most:       # too many for a decode step in the middle of a prefill step
            between = None
        if not images and (not decodes or not prompts or not between or sum(n for _, n in plan) <= most):
            self._forward(plan)
            return
        self._prompts = [r for r, _ in prompts]
        try:
            if decodes:
                self._decode(decodes)
            self._blocks_for_between([r for r, _ in decodes if r.status == Status.RUNNING])
            self._encode(images)
            self._forward(prompts, between=between)
        finally:
            self._prompts = []

    # ---- decode steps between the layers of a prefill step. A step with a prompt takes 0.2 to 5 s, and in the meantime the
    # other requests' next tokens would have to wait. So they do not take part in it, but have steps of their own: one before
    # it, and then one about every PAUSE seconds. (Each makes the prompt wait for as long as it takes, about 40 ms.)
    PAUSE = 0.08
    BETWEEN_TOKENS = 640            # KV set aside for these steps, all requests together: 40 steps of 16 tokens
    _prompts: list[Request] = []    # the requests whose prompts such a step computes
    _between = False                # is it one of those steps now?
    _decoded_at = _decode_time = 0.0        # end of the last one, and what they took since step() began

    def _decode(self, plan: list[tuple[Request, int]]):
        start = time.monotonic()
        self._forward(plan)
        self._decoded_at = time.monotonic()
        self._decode_time += self._decoded_at - start

    def _blocks_for_between(self, reqs: list[Request]):
        """KV blocks for these requests' next tokens, if enough are left for the prompts and a few steps after this one."""
        for r in reqs:
            most = min(r.num_tokens + self.BETWEEN_TOKENS // len(reqs), len(r.prompt_ids) + r.params.max_tokens,
                       self.config.max_model_len)
            for upto in (most, min(most, r.num_tokens + self.config.block_size)):
                if self._grow(r, upto, len(self.running) + self._prompt_blocks()):
                    break

    def _decode_between(self):
        """(Qwen4Model.step's `between`)"""
        if time.monotonic() - self._decoded_at < self.PAUSE:
            return
        reqs = [r for r in sorted(self.running, key=lambda r: r.arrival) if r not in self._prompts
                and r.num_tokens - r.num_cached == 1 and not self._blocks_needed(r, r.num_tokens)]
        for r in reqs:
            r.verify = self._num_verify(r, len(r.blocks) * self.config.block_size - r.num_tokens)
        if reqs:
            self._between = True
            try:
                self._decode([(r, 1 + r.verify) for r in reqs])
            finally:
                self._between = False

    def _num_verify(self, req: Request, most: int) -> int:
        """How many of its drafts a request that decodes verifies in the next step: what fits (most: into the caller's
        limits), and leaves room for the token sampled after them."""
        c = self.config
        return max(0, min(len(req.drafts), self._room() if c.speculative else 0, most, c.max_model_len - req.num_tokens - 1,
                          req.params.max_tokens - len(req.output_ids) - 1))

    def _forward(self, plan: list[tuple[Request, int]], between=None):
        """One step of the model for (request, tokens) each, and what follows from its logits."""
        seqs, rows = [], []   # rows: (logit row, request, context extra)
        # one for each request that verifies drafts; those with a copy of a state are used last
        spares = sorted([*self.spare_slots, *self.free_slots], key=lambda s: s not in self.copies)
        snaps = []            # (request, prefix cache entry) whose snapshots this step writes
        c = self.config       # ahead: tokens a prefill's next chunk can have at most
        ahead = c.decode_prefill_tokens if c.decode_prefill_tokens > 0 and len(self.running) > 1 else c.max_num_batched_tokens
        for j, (r, n) in enumerate(plan):
            if r.verify and not spares:      # new requests have just taken the last free slots
                r.verify, n = 0, 1
                plan[j] = r, n
            if r.verify:
                d = r.drafts[: r.verify]
                spare = spares.pop()
                self.copies.pop(spare, None)
                seqs.append(self._seq(r, [r.output_ids[-1], *d], r.num_cached, decode=True, logit_rows=len(d) + 1,
                                      spare=spare))
                rows += [(len(rows) + k, r, d[:k]) for k in range(len(d) + 1)]
            else:
                done = r.num_cached + n == r.num_tokens
                snap = None
                if r.snap_points and r.num_cached < r.snap_points[0] <= r.num_cached + n:
                    point = r.snap_points.pop(0)
                    kind = ("system" if point == r.shared_pos else "fork" if point == r.fork_pos else
                            "inner" if r.snap_points else "end")
                    entry = self.prefix.reserve(r.keys(c.block_size), point, kind, r.prompt_end(c.block_size))
                    if entry is not None:
                        snaps.append((r, entry))
                    # without a row the state is still rounded there, so outputs do not depend on it
                    snap = (-1 if entry is None else entry.snap, point - r.num_cached)
                end = r.num_cached + n
                seqs.append(self._seq(r, r.ids(r.num_cached, end), r.num_cached, logit_rows=int(done), snapshot=snap,
                                      decode=None if snap is None else False,       # (only prefill kernels take snapshots)
                                      next_tokens=None if done else r.ids(end, end + ahead)))
                if done:
                    rows.append((len(rows), r, []))
        batch = ForwardBatch(seqs, self.config.block_size)
        try:
            res = self.model.step(batch, self.cache, snapshots=self.prefix.snapshots if snaps else None, between=between)
        except BaseException:
            for _, entry in snaps:
                self.prefix.cancel(entry)
            raise
        for r, entry in snaps:
            self.prefix.commit(entry, r.blocks)

        starts = {id(r): r.num_cached for r, _ in plan}
        for r, n in plan:
            if r.verify:
                continue
            r.num_cached += n
            if r.num_cached <= len(r.prompt_ids):
                self.stats["prompt_tokens"] += n
        if self.prefix is not None:
            self.stats["prefix_cache_hits"] = self.prefix.hits
            self.stats["prefix_cache_hit_tokens"] = self.prefix.hit_tokens
        if rows:
            tokens, lps = self._sample(res.logits, rows)
            out = {}
            for (_, r, extra), tok, lp in zip(rows, tokens, lps):
                out.setdefault(id(r), []).append((int(tok), lp))
            rollback = []
            for r, _ in plan:
                got = out.get(id(r))
                if got is None:
                    continue
                if not r.verify:
                    self._append_token(r, *got[0])
                    continue
                d = r.drafts[: r.verify]
                a = 0                        # accepted drafts: the leading ones the model agrees with
                while a < len(d) and got[a][0] == d[a]:
                    a += 1
                self.stats["spec_steps"] += 1
                self.stats["spec_drafted"] += len(d)
                self.stats["spec_accepted"] += a
                self.stats["spec_accepted_first"] += a > 0
                r.num_cached += a + 1        # [last, d[0] .. d[a-1]] are committed
                for tok, lp in got[: a + 1]:
                    if r.status != Status.RUNNING:
                        break
                    self._append_token(r, tok, lp)
                if a < len(d) and r.status == Status.RUNNING:   # undo the rejected drafts' state
                    rollback.append((r.slot, a + 1, r.slot))
            rollback += self._copy_states(plan, starts, spares)
            if rollback:
                self.model.rollback(self.cache, res, rollback)
        if self.config.speculative:
            if not self._mtp:
                self._draft_block(plan, res, starts)
            elif self._max_drafts():
                self._draft(plan, res, starts)
            else:   # busy: skip MTP entirely (its KV gets holes there, which only lowers acceptance later)
                for r, _ in plan:
                    r.drafts = []
        self.stats["steps"] += 1

    def _copy_states(self, plan, starts, spares: list[int]) -> list:
        """Requests whose output has just passed the end of a KV block: copy their state there to a free slot, if any of
        `spares` is left, for _keep_answer. Returns what Qwen4Model.rollback has to do for it, as a verify step may
        have gone on beyond that point."""
        out, bs = [], self.config.block_size
        for r, n in plan if self.prefix is not None and self.config.cache_answers else ():
            pos = r.num_cached // bs * bs
            k = pos - starts[id(r)]              # tokens of this step up to there
            if r.status != Status.RUNNING or k <= 0 or pos <= len(r.prompt_ids) or not (r.verify or k == n):
                continue
            if self.copies.get(r.copy_slot) is not r:
                r.copy_slot = next((s for s in spares if s not in self.copies), -1)
                if r.copy_slot < 0:
                    continue
                self.copies[r.copy_slot] = r
            r.copy_pos = pos
            if k < n:
                out.append((r.slot, k, r.copy_slot))
            else:
                self.cache.copy_slot(r.slot, r.copy_slot)
        return out

    def _keep_answer(self, req: Request):
        """Enter the last copy of a request's state into the prefix cache, when it ends (the next turn of a chat repeats the
        answer) or has to stop. (From a step before the last one: the MTP has not run over that one's tokens.)"""
        if self.copies.get(req.copy_slot) is not req:
            return
        bs = self.config.block_size
        entry = self.prefix.reserve(req.keys(bs), req.copy_pos, "answer", req.prompt_end(bs))
        if entry is not None:
            self.prefix.save(req.copy_slot, entry.snap)
            self.prefix.commit(entry, req.blocks)

    def _read_ahead(self, reqs: list[Request], copies: dict):
        """Host reads for the next step of reqs (the last token, and the drafts so far or the likely ones in `copies`).
        Called right after an MTP pass is launched: this thread would only wait for it."""
        self.model.read_ahead(self.cache, [(r.slot, [r.output_ids[-1], *copies.get(r.id, r.drafts)]) for r in reqs])

    def _copies(self, reqs: list[Request]) -> dict:
        """{request id: tokens that may follow}, copied from where the end of the request's text occurred before."""
        room, out = self._room(), {}
        if not self.config.prompt_lookup or room <= self._max_drafts():
            return out
        for r in reqs:
            if r.lookup is None:
                r.lookup = PromptLookup(r.prompt_ids)
            r.lookup.extend(r.output_ids[r.lookup.n - len(r.prompt_ids):])
            out[r.id] = r.lookup.draft(room)
        return out

    def _uses_hl(self, reqs: list[Request]) -> bool:
        """Does hl-drafter draft along? Only for a request that runs alone: its thresholds are measured for that."""
        return self.hl is not None and len(reqs) == 1 and self._num_active() == 1 and self._max_drafts() > 0

    def _read_for(self, req: Request, drafts: list[int], read: list[int] | None = None, guess: bool = True) -> list[int]:
        """_read_ahead for drafts of hl-drafter, and for its guess at what follows them, unless that begins with what was
        read before (`read`): other tokens make the model read all of them again. Returns what is read."""
        if read is not None and read[: len(drafts)] == drafts:
            return read
        read = self.hl.guess(req, drafts) if guess else drafts
        self._read_ahead([req], {req.id: read})
        return read

    def _draft_hl(self, req: Request, mres, row: int, head, head_ids):
        """The rest of _draft for one request, with hl-drafter: it may end the passes of the MTP earlier, and the drafts are
        the likelier ones of both."""
        tokens, probs, read = [], [], None
        most = min(self._max_drafts(), len(self.DRAFT_MIN_P))
        while True:
            read = self._read_for(req, tokens, read)
            d, p = self._greedy_p(mres.logits, 1, head_ids)[0]
            tokens.append(d)
            probs.append(p)
            k = len(tokens)
            # (the block as in _draft)
            if k >= most or self.hl.enough(req, tokens, probs) or not self._grow(req, req.num_cached + k):
                break
            mb = ForwardBatch([self._seq(req, tokens[-1:], req.num_cached + k - 1, decode=True, logit_rows=1)],
                              self.config.block_size)
            mres = self.model.mtp_step(mb, self.cache, mres.hidden, _padded([row], np.int32, mb.padded_tokens), head)
            row = 0
        req.drafts = self.hl.combine(req, tokens, probs, self._room())
        self._read_for(req, req.drafts, read, guess=False)

    def _head_for(self, reqs: list[Request]):
        """(LM head to draft with, token ids of its rows), None for the model's own head / all tokens."""
        h = self.draft_head
        if not isinstance(h, SubsetHead):
            return h, self._output_ids
        return (h.weight, h.ids) if all(h.covers(r.prompt_ids, r.output_ids) for r in reqs) else (None, self._output_ids)

    @property
    def _output_ids(self):
        """The token of each row of the model's LM head, None if that is the row itself."""
        return None if self.output_vocab is None else self.output_vocab.ids

    # A draft is verified only if the MTP gives it and the drafts before it together at least this
    # probability (first, second, third draft). A verified token costs 4-5 ms, much of it for experts
    # that are not cached, and unlikely drafts were rejected 9 times in 10. (0.4, 0.5, 0.8) and
    # (0.5, 0.65, 0.9) were 4-6% slower.
    DRAFT_MIN_P = (0.3, 0.5, 0.8)
    # With more requests than gain from that on a small expert cache (Qwen4Model.draft_requests), each gets one draft at most,
    # and only from this probability on.
    SURE_P = 0.9

    def _draft(self, plan, res, starts):
        """Run the MTP layer over every position committed this step (keeps its KV complete) and
        take a draft for each request that decodes next. If a copy of the request's own text starts with the same
        token (_copies), the copy is the draft. Otherwise, while the drafts are likely enough
        (DRAFT_MIN_P, SURE_P), up to _max_drafts() in all, another MTP pass drafts one more token: its input
        hidden state is the MTP output of the row that drafted the last one, standing in for the main
        model's at that position."""
        c = self.config
        seqs, rows, need, last = [], [], [], []
        row0 = mrow = 0
        for r, n in plan:
            first = row0
            row0 += n
            r.drafts = []
            if r.status != Status.RUNNING:
                continue
            start = starts[id(r)]
            m = r.num_cached - start                     # positions committed this step
            if m <= 0:
                continue
            # (with one token left of a prompt there is no output yet that a draft could follow)
            want = r.num_cached == r.num_tokens - 1 and len(r.output_ids) > 0
            # row p pairs the hidden state at p with the token at p + 1
            seqs.append(self._seq(r, r.ids(start + 1, start + m + 1), start, ahead=1, decode=bool(r.verify) or None,
                                  logit_rows=int(want)))
            rows += range(first, first + m)
            mrow += m
            if want:
                need.append(r)
                last.append(mrow - 1)                    # this request's last row in the MTP batch
        if not seqs:
            return
        mb = ForwardBatch(seqs, c.block_size)
        head, head_ids = self._head_for(need)
        mres = self.model.mtp_step(mb, self.cache, res.hidden, _padded(rows, np.int32, mb.padded_tokens), head)
        self.model.experts.maintain()     # here because this thread would only wait for the MTP pass
        if not need:
            return
        if self._uses_hl(need):
            return self._draft_hl(need[0], mres, last[0], head, head_ids)
        prob = [1.0] * len(need)
        copies, least = self._copies(need), self.DRAFT_MIN_P
        if self._num_active() > getattr(self.model, "draft_requests", 99):
            least = (self.SURE_P,)
        most = min(self._max_drafts(), len(least))
        for k in range(most):
            self._read_ahead(need, copies)
            nxt = []                 # (request, probability of its drafts, row of the last one's hidden state)
            for r, q, row, (d, p) in zip(need, prob, last, self._greedy_p(mres.logits, len(need), head_ids)):
                copy = copies.pop(r.id, None)
                if copy and copy[0] == d:
                    r.drafts = copy
                elif q * p >= least[k]:
                    r.drafts.append(d)
                    # the next pass writes MTP KV at the position before that draft, so the block must
                    # exist; the next verify needs it anyway
                    if k + 1 < most and self._grow(r, r.num_cached + k + 1):
                        nxt.append((r, q * p, row))
            if not nxt:
                return
            need, prob = [r for r, _, _ in nxt], [q for _, q, _ in nxt]
            mb = ForwardBatch([self._seq(r, r.drafts[-1:], r.num_cached + k, decode=True, logit_rows=1) for r in need],
                              c.block_size)
            mres = self.model.mtp_step(mb, self.cache, mres.hidden,
                                       _padded([row for _, _, row in nxt], np.int32, mb.padded_tokens), head)
            last = list(range(len(need)))

    # A draft of the draft model is verified if it gives it and those before it together at least this probability. (12 prompts,
    # temperature 1: 0.1, 0.2 and 0.5 were 1 to 4% slower.)
    DFLASH2_MIN_P = 0.3
    _contexts: dict[int, list] = {}     # request id -> [context slot, first position it has, end]: what the draft model sees

    def _full(self, head):
        """The LM head to draft with: this one, or the model's own (None)."""
        return self.model.w.lm_head if head is None else head

    def _keep_context(self, plan, res, starts):
        """Give the draft model its context for the tokens committed in this step, of as many requests as it has slots for. A
        request may start in the middle: what comes from the prefix cache, or had no slot, is left out."""
        d = self.model.draft
        rows, positions, slots, row0 = [], [], [], 0
        for r, n in plan:
            first, start, end = row0, starts[id(r)], r.num_cached
            row0 += n
            if r.status != Status.RUNNING or end <= start:
                continue
            c = self._contexts.get(r.id)
            if c is None:
                free = set(range(d.CONTEXTS)) - {c[0] for c in self._contexts.values()}
                if not free:
                    continue
                c = self._contexts[r.id] = [min(free), start, start]
            begin = max(start, end - d.window)
            if begin != c[2]:
                c[1] = begin
            c[2] = end
            rows += range(first + begin - start, first + end - start)
            positions += range(begin, end)
            slots += [c[0]] * (end - begin)
        if rows:
            d.store(res.context, rows, positions, slots)

    def _draft_block(self, plan, res, starts):
        """_draft with the DFlash2 model: one pass drafts all tokens of all requests."""
        self._keep_context(plan, res, starts)
        for r, _ in plan:
            r.drafts = []
        d, most = self.model.draft, self._max_drafts()
        need = [r for r, _ in plan if r.status == Status.RUNNING and r.num_cached == r.num_tokens - 1 and r.output_ids
                and r.id in self._contexts]
        if not need or not most:
            self.model.experts.maintain()
            return
        least = self.DFLASH2_MIN_P
        if self._num_active() > getattr(self.model, "draft_requests", 99):
            most, least = 1, self.SURE_P
        most = min(most, self.model_cls.decode_tokens // len(need) - 1)     # (more than are active, after a step with prompts)
        head, ids = self._head_for(need)
        started = d.start([(*self._contexts[r.id][:2], r.num_cached, r.output_ids[-1]) for r in need], most, self._full(head), ids)
        hl = self._uses_hl(need)
        if hl:
            read = self._read_for(need[0], [])
        else:
            copies = self._copies(need)
            self._read_ahead(need, copies)
        self.model.experts.maintain()       # (as in _draft: this thread would only wait)
        if hl:
            tokens, probs = d.finish(started)[0]
            need[0].drafts = self.hl.combine(need[0], [int(t) for t in tokens], [float(p) for p in probs], self._room())
            self._read_for(need[0], need[0].drafts, read, guess=False)
            return
        for r, (tokens, probs) in zip(need, d.finish(started)):
            copy = copies.get(r.id)
            if copy and copy[0] == tokens[0]:
                r.drafts = copy
                continue
            p = 1.0
            for t, q in zip(tokens, probs):
                p *= q
                if p < least:
                    break
                r.drafts.append(t)

    @staticmethod
    def _greedy_p(logits: DT, n: int, ids=None) -> list[tuple[int, float]]:
        """(best token, its probability) of each of the first n rows; ids: the token of each logit column
        (default: itself)."""
        P = logits.shape[0]
        out, lp = DT.empty((P,), "i32"), DT.empty((P,), "f32")
        sampling.sample(logits, _padded([], np.float32, P), _padded([1.0] * P, np.float32, P),
                        _padded([], np.int32, P), _padded([], np.int32, P), out, n_rows=n)
        sampling.logprobs(logits, out, 0, lp, DT.empty((P, sampling.TOP_COLS), "i32"),
                          DT.empty((P, sampling.TOP_COLS), "f32"), n_rows=n)
        best, p = out.numpy()[:n], np.exp(lp.numpy()[:n])
        return [(int(d), float(q)) for d, q in zip(best if ids is None else ids[best], p)]

    def _sample(self, logits: DT, rows: list[tuple[int, Request, list[int]]]):
        """Sample logit row j for rows[j] = (j, request, extra), where extra are tokens that precede
        this row but are not yet in output_ids (a draft being verified). Returns (tokens, logprob
        entries or None per row). Logits have a column per token of output_vocab; tokens in and out are ids."""
        vocab = self.output_vocab
        n = len(rows)
        P = logits.shape[0]  # padded row count; per-row arrays match it
        reqs = [r for _, r, _ in rows]
        n_out = [len(r.output_ids) + len(extra) for _, r, extra in rows]     # tokens before each row
        p = [r.params for r in reqs]
        # sparse presence/frequency penalties over generated tokens
        pen = [(j, r) for j, r in enumerate(reqs)
               if (r.params.presence_penalty or r.params.frequency_penalty) and n_out[j]]
        want_lp = [r.params.logprobs is not None for r in reqs]
        raw = logits
        if pen:
            if any(want_lp):  # logprobs are reported from the raw logits: penalize a copy
                logits = DT.empty(raw.shape, "f32").copy_(raw)
            ids, counts, prow = [], [], []
            for j, r in pen:
                for tok, cnt in Counter(r.output_ids + rows[j][2]).items():
                    if vocab is not None:
                        tok = int(vocab.column[tok])
                        if tok < 0:              # in a draft copied from the prompt
                            continue
                    ids.append(tok); counts.append(cnt); prow.append(j)
            sampling.apply_penalties(logits, _padded(ids, np.int32), _padded(counts, np.int32),
                                     _padded(prow, np.int32), _padded([q.presence_penalty for q in p], np.float32, P),
                                     _padded([q.frequency_penalty for q in p], np.float32, P))
        seeds = []
        for r, m in zip(reqs, n_out):
            if r.params.seed is not None:   # depends only on the token index: same with or without drafts
                seeds.append((r.params.seed * 1_000_003 + m * 7919) & 0x7FFFFFFF)
            else:
                seeds.append(random.getrandbits(31))
        out = DT.empty((P,), "i32")
        sampling.sample(logits, _padded([q.temperature for q in p], np.float32, P),
                        _padded([q.top_p for q in p], np.float32, P), _padded([q.top_k for q in p], np.int32, P),
                        _padded(seeds, np.int32, P), out, n_rows=n)
        toks = out.numpy()[:n]
        if vocab is not None:
            toks = vocab.ids[toks]
        if not any(want_lp):
            return toks, [None] * n
        k = max(r.params.logprobs for r, w in zip(reqs, want_lp) if w)
        lp, ti, tl = DT.empty((P,), "f32"), DT.empty((P, sampling.TOP_COLS), "i32"), DT.empty((P, sampling.TOP_COLS), "f32")
        sampling.logprobs(raw, out, k, lp, ti, tl, n_rows=n)
        lp, ti, tl = lp.numpy(), ti.numpy(), tl.numpy()
        if vocab is not None:
            ti = vocab.ids[ti[:n, :k]]       # (the padding rows and columns were not written)
        entries = []
        for j, r in enumerate(reqs):
            if not want_lp[j]:
                entries.append(None)
                continue
            kk = r.params.logprobs
            entries.append((int(toks[j]), float(lp[j]), [(int(ti[j, c]), float(tl[j, c])) for c in range(kk)]))
        return toks, entries

    def _append_token(self, req: Request, tok: int, lp=None):
        params = req.params
        req.output_ids.append(tok)
        self.stats["generated_tokens"] += 1
        is_eos = (tok in self.config.eos_token_ids and not params.ignore_eos) or tok in params.stop_token_ids
        if is_eos:
            self._finish(req, "stop", new_ids=[tok])
            return
        text = req.detok.add([tok])
        lps = [lp] if lp is not None else None
        if req.detok.stopped:
            self._finish(req, "stop", new_ids=[tok], text=text, logprobs=lps)
        elif len(req.output_ids) >= params.max_tokens or req.num_tokens >= self.config.max_model_len:
            self._finish(req, "length", new_ids=[tok], text=text, logprobs=lps)
        else:
            self._emit(req, Output(text=text, token_ids=[tok], logprobs=lps))

    def _finish(self, req: Request, reason: str, new_ids=(), text: str = "", error: str | None = None,
                logprobs=None):
        if req.status == Status.FINISHED:
            return
        if reason in ("stop", "length") and req.detok is not None:
            text += req.detok.flush()
        if req in self.running:
            self.running.remove(req)
        if req in self.waiting:
            self.waiting.remove(req)
        if reason in ("stop", "length"):
            self._keep_answer(req)
        self._release(req)
        req.status = Status.FINISHED
        self._emit(req, Output(text=text, token_ids=list(new_ids), finished=True,
                               finish_reason=reason, error=error, logprobs=logprobs))

    def _emit(self, req: Request, out: Output):
        out.prompt_tokens = len(req.prompt_ids)
        out.completion_tokens = len(req.output_ids)
        out.cached_tokens = req.cached_tokens
        try:
            req.callback(out)
        except Exception:  # noqa: BLE001
            log.exception("request callback failed")
