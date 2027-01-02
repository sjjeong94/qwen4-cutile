import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

from qwen4_cutile.model.mrope import ImageSpan, RopePositions

_ids = itertools.count()


@dataclass
class SamplingParams:
    max_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    seed: int | None = None
    stop: list[str] = field(default_factory=list)
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False
    logprobs: int | None = None      # None: off; k >= 0: logprob of each token plus top-k alternatives


class Status(Enum):
    WAITING = 0
    RUNNING = 1
    FINISHED = 2


@dataclass
class Output:
    """Incremental result pushed to the request's callback after every step."""
    text: str                    # newly finalized text (stop strings already removed)
    token_ids: list[int]         # newly generated token ids
    finished: bool = False
    finish_reason: str | None = None   # "stop" | "length" | "abort" | "error"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    error: str | None = None
    # one entry per new token when logprobs were requested: (token_id, logprob, [(id, logprob), ...])
    logprobs: list[tuple[int, float, list[tuple[int, float]]]] | None = None


@dataclass
class Request:
    prompt_ids: list[int]
    params: SamplingParams
    callback: Callable[[Output], None]
    id: int = field(default_factory=lambda: next(_ids))
    arrival: float = field(default_factory=time.monotonic)
    images: list[ImageSpan] = field(default_factory=list)   # of the prompt, in its order
    rope: RopePositions | None = None       # (made of them)

    status: Status = Status.WAITING
    output_ids: list[int] = field(default_factory=list)
    slot: int = -1
    blocks: list[int] = field(default_factory=list)
    num_cached: int = 0          # tokens whose KV / state is in the cache
    aborted: bool = False
    detok: object = None
    snap_points: list[int] = field(default_factory=list)   # prefix cache: snapshot the state as num_cached reaches each
    shared_pos: int = 0             # prefix cache: end of the system prompt, in whole blocks (0: none worth caching)
    fork_pos: int = 0               # ... and where it parts from an earlier request, if there is a snapshot for that
    cached_tokens: int = 0          # prompt tokens served from the prefix cache
    drafts: list = field(default_factory=list)   # guesses at the tokens after the last one (Engine._draft)
    verify: int = 0                 # drafts verified this step: tokens [last, *drafts[:verify]]
    lookup: object = None           # PromptLookup over the tokens
    hl: object = None               # hl-drafter's session over the tokens
    copy_slot: int = -1             # state slot with a copy of the state at copy_pos, if Engine.copies says so
    copy_pos: int = 0
    _keys: list[int] = field(default_factory=list)

    def __post_init__(self):
        if self.images:
            self.rope = RopePositions(self.images)

    @property
    def all_ids(self) -> list[int]:
        return self.prompt_ids + self.output_ids

    def ids(self, start: int, end: int) -> list[int]:
        """all_ids[start:end], without a copy of all the others."""
        p = len(self.prompt_ids)
        return self.prompt_ids[start:end] + self.output_ids[max(0, start - p) : max(0, end - p)]

    def prompt_end(self, block: int) -> int:
        """The end of the prompt's last whole block that leaves a token to compute."""
        return (len(self.prompt_ids) - 1) // block * block

    def keys(self, block: int) -> list[int]:
        """keys[k] stands for the tokens of the first k + 1 whole blocks (a hash chain): what the prefix cache compares
        requests by. Always the same list, which gets longer with the output. A block with tokens of images stands for
        their contents too: the placeholders of all images are the same token."""
        for k in range(len(self._keys), self.num_tokens // block):
            before = self._keys[-1] if k else 0
            start, end = k * block, (k + 1) * block
            images = tuple(m for m in self.images if m.start < end and start < m.end)
            self._keys.append(hash((before, tuple(self.ids(start, end)), *images)))
        return self._keys

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.output_ids)
