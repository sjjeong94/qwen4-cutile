"""Drafts of hl-drafter (github.com/sjjeong94/hl-drafter) next to those of the MTP or the DFlash2 model. It counts what the model
has put out after similar text and looks for copies in the request's own, without a neural network: about 50 us for a draft."""

from pathlib import Path

from qwen4_cutile.model.registry import tokenizer_dir

MODEL = "qwen4-35b-a3b"


class HLDrafter:
    # Drafts go on while they are right together with at least this chance, by what else drafts
    CHAIN = {"mtp": 0.25, "dflash2": 0.22}
    # Another pass of the MTP (1.2 ms) is not worth it if the first one agrees and the token after it is this certain
    SURE = 0.8
    # ... or if its drafts so far are together less likely than this
    ANOTHER_PASS = 0.5
    # Tokens whose n-gram rows are read while the draft model runs
    AHEAD = 8

    def __init__(self, tables, model_dir, other: str):
        """tables: file made by `hl fit` and `hl guide`; other: what else drafts, "mtp" or "dflash2"."""
        try:
            from hl_drafter import Drafter
        except ImportError as e:
            raise ImportError("drafts of hl-drafter need its Python package, see docs/speculative-decoding.md") from e
        self.drafter, self.other = Drafter.from_pretrained(MODEL, tables=tables), other
        self.drafter.check_tokenizer((Path(tokenizer_dir(model_dir)) / "tokenizer.json").read_bytes())
        self.drafter.session([0]).combine(other, [], [])       # raises if the tables do not know the other one

    def session(self, req):
        """That of a request, with all its tokens."""
        if req.hl is None:
            req.hl = self.drafter.session(req.prompt_ids)
        req.hl.commit(req.output_ids[len(req.hl) - len(req.prompt_ids):])
        return req.hl

    def guess(self, req, drafts: list[int]) -> list[int]:
        """`drafts` and what will probably be drafted after them."""
        return [*drafts, *self.session(req).draft(self.AHEAD, 0.2, drafts)[0]]

    def enough(self, req, tokens: list[int], probs: list[float]) -> bool:
        """Is another pass of the MTP not worth its time after these drafts of it?"""
        chance = 1.0
        for p in probs:
            chance *= p
        if chance < self.ANOTHER_PASS:
            return True
        second = self.session(req).second(self.other) if len(tokens) == 1 else None
        return second is not None and second[0] == tokens[0] and second[2] >= self.SURE

    def combine(self, req, tokens: list[int], probs: list[float], most: int) -> list[int]:
        """Up to `most` drafts from those of the other one, which gives them these probabilities, and its own."""
        return self.session(req).combine(self.other, tokens, probs, most, self.CHAIN[self.other])[0]
