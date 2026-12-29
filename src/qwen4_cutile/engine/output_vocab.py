"""The tokens that the model may put out, for an LM head without the rows of other languages.

Only the head gets smaller. Token ids stay as they are, for two reasons: the n-gram table hashes them (new ids
would read other rows of it), and prompts in any language are tokenized and understood as before. The engine turns the
columns of the logits back into token ids (OutputVocab.ids) where it reads the sampled tokens.

A token of a left out language cannot be spelled from its UTF-8 bytes either, wherever the lead byte tells: E4 to E9
start the characters U+4000 to U+9FFF and nothing else, so without the tokens that contain them no Chinese character of
the main block can come out. Lead bytes shared with something that stays (E3: kana and the Hangul letters of "ㅋㅋ") do stay.
"""

import unicodedata

import numpy as np

OUTPUT_VOCABS = ("all", "ko-en")
ROWS = 128          # the head's rows are a multiple of the widest output tile of kernels/gemm.py

# Korean, English, code. Symbols, not letters, of any language, apart from the punctuation of Chinese and Japanese.
FREE = ((0x0000, 0x007F), (0x0080, 0x00BF), (0x00D7, 0x00D7), (0x00F7, 0x00F7), (0x0300, 0x036F),
        (0x1100, 0x11FF), (0x2000, 0x2BFF), (0x3000, 0x3000), (0x3003, 0x3003), (0x3008, 0x301F), (0x3130, 0x318F),
        (0x3200, 0x321E), (0x3260, 0x327F), (0x3380, 0x33DF), (0xAC00, 0xD7A3), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
        (0xFFFD, 0xFFFD), (0x1D400, 0x1D7FF), (0x1F000, 0x1FAFF))
# Accented Latin and Greek letters: only tokens of one letter. They spell names, "café" and formulas; the longer tokens
# are words and syllables of other languages.
SINGLE = ((0x00C0, 0x017F), (0x0370, 0x03FF))


def _in(c: int, ranges) -> bool:
    return any(a <= c <= b for a, b in ranges)


def _incomplete(b: bytes) -> tuple[int, int] | None:
    """The characters (first, last) that an incomplete UTF-8 sequence at the end of b can become; None: there is none."""
    for n in range(1, min(4, len(b) + 1)):
        lead = b[-n]
        if 0x80 <= lead < 0xC0:
            continue
        size = 2 if 0xC0 <= lead < 0xE0 else 3 if 0xE0 <= lead < 0xF0 else 4 if 0xF0 <= lead < 0xF8 else 1
        if size <= n:
            return None
        c = lead & (0x7F >> size)
        for x in b[len(b) - n + 1:]:
            c = c << 6 | x & 0x3F
        shift = 6 * (size - n)
        return c << shift, (c + 1 << shift) - 1
    return None


def keeps(b: bytes) -> bool:
    """Whether a token of these bytes is of use for text in Korean, English or code."""
    b = b.lstrip(bytes(range(0x80, 0xC0)))          # the end of a character that an earlier token began
    part = _incomplete(b)
    if part is not None:
        if not any(a <= part[1] and part[0] <= z for a, z in FREE + SINGLE):
            return False
    text = b.decode("utf-8", errors="ignore")
    if part is None and text.encode() != b:         # bytes that are never UTF-8 (C0, F8 and so on)
        return False
    single = [ch for ch in text if _in(ord(ch), SINGLE) and not _in(ord(ch), FREE)]
    if not all(_in(ord(ch), FREE) for ch in text if ch not in single):
        return False
    return not single or sum(unicodedata.category(ch)[0] == "L" for ch in text) == 1


def _byte_of() -> dict[str, int]:
    """Characters of byte-level BPE token strings -> bytes (GPT-2's table)."""
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in set(plain)]
    return {chr(b): b for b in plain} | {chr(256 + i): b for i, b in enumerate(rest)}


class OutputVocab:
    """ids: the token of each row of the head. column: the row of each token, -1 for those left out. front: so many rows at
    the start are those of the draft head, which then needs no copy (0: the rows are in the order of the tokens)."""

    def __init__(self, ids: np.ndarray, vocab_size: int, front: int = 0):
        self.ids, self.front = np.asarray(ids, np.int64), front
        self.column = np.full(vocab_size, -1, np.int64)
        self.column[self.ids] = np.arange(len(self.ids))

    def with_front(self, ids: np.ndarray) -> "OutputVocab":
        """The same tokens, with the rows of `ids` first."""
        rest = np.ones(len(self.ids), bool)
        rest[self.column[ids]] = False
        return OutputVocab(np.concatenate([ids, self.ids[rest]]), len(self.column), len(ids))

    @classmethod
    def select(cls, tokenizer, name: str, vocab_size: int) -> "OutputVocab | None":
        """None for "all". vocab_size: rows of the checkpoint's head, which has some more than there are tokens; those fill
        up the last tile, as they are no tokens and the full head has them too."""
        if name not in OUTPUT_VOCABS:
            raise ValueError(f"output_vocab must be one of {', '.join(OUTPUT_VOCABS)}")
        if name == "all":
            return None
        special, byte_of = set(tokenizer.get_added_tokens_decoder()), _byte_of()
        size = tokenizer.get_vocab_size()
        ids = [t for t in range(size)
               if t in special or keeps(bytes(byte_of[ch] for ch in tokenizer.id_to_token(t)))]
        fill = -len(ids) % ROWS
        if size + fill > vocab_size:
            raise ValueError(f"the head has no {fill} rows without a token to fill up the last tile")
        return cls(np.array(ids + list(range(size, size + fill))), vocab_size)
