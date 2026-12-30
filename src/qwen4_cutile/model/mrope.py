"""Images in a prompt, and the rotary positions (t, h, w) that they give its tokens, as Qwen4MoeModel.get_rope_index of transformers.

Text counts on by one in all three components. The tokens of an image share the t of its first one, and h and w count
its rows and columns from there; the text after it goes on from the largest of them. So behind an image the rotary
position of a token is lower than its place in the sequence, which the KV cache, the indexer's groups and the
attention masks go by."""

import hashlib
from dataclasses import dataclass, field

import numpy as np


class Image:
    """An image and, once the encoder has seen it, the embeddings of its tokens. Requests may share it."""

    def __init__(self, pixels: np.ndarray):
        """pixels: uint8 RGB [height, width, 3], in a size that the encoder takes (VisionEncoder.grid)."""
        self.pixels, self.shape = pixels, pixels.shape
        self.digest = hashlib.sha256(repr(pixels.shape).encode() + np.ascontiguousarray(pixels).tobytes()).digest()
        self.embeds: np.ndarray | None = None       # bf16 bits [tokens, hidden]; then the pixels are gone


@dataclass(frozen=True)
class ImageSpan:
    """The placeholder tokens of one image in a prompt."""
    start: int          # position of the first one in the sequence
    rows: int           # the image's grid, a token each
    cols: int
    digest: bytes       # stands for the content: the token ids of two images do not differ
    image: Image | None = field(default=None, compare=False, repr=False)

    @property
    def end(self) -> int:
        return self.start + self.rows * self.cols


class RopePositions:
    def __init__(self, images: list[ImageSpan]):
        """images: in the order of the sequence."""
        self.start = np.array([m.start for m in images], np.int64)
        self.end = np.array([m.end for m in images], np.int64)
        self.cols = np.array([m.cols for m in images], np.int64)
        assert (self.start[1:] >= self.end[:-1]).all()
        saved = [m.rows * m.cols - max(m.rows, m.cols) for m in images]
        self.lag = np.concatenate([[0], np.cumsum(saved, dtype=np.int64)])     # sequence less rotary position: after k images

    def at(self, seq) -> np.ndarray:
        """[n, 3] rotary positions of the tokens at these places in the sequence."""
        seq = np.asarray(seq, np.int64)
        k = np.searchsorted(self.start, seq, side="right")      # images that began up to there
        out = np.repeat((seq - self.lag[k])[:, None], 3, axis=1)
        inside = np.nonzero((k > 0) & (seq < self.end[k - 1]))[0] if len(self.start) else []
        if len(inside):
            m = k[inside] - 1
            row, col = np.divmod(seq[inside] - self.start[m], self.cols[m])
            first = self.start[m] - self.lag[m]
            out[inside] = np.stack([first, first + row, first + col], axis=1)
        return out


def place_images(ids: list[int], pad: int, images: list[tuple[Image, int, int]]) -> tuple[list[int], list[ImageSpan]]:
    """Put as many placeholders as an image has tokens where the prompt has one `pad`. images: (image, rows, columns of its
    tokens), in the order of the prompt. -> the ids, and where the images are"""
    if ids.count(pad) != len(images):
        raise ValueError(f"{ids.count(pad)} image placeholders in the prompt for {len(images)} images")
    out, spans, todo = [], [], iter(images)
    for tok in ids:
        if tok == pad:
            image, rows, cols = next(todo)
            spans.append(ImageSpan(len(out), rows, cols, image.digest, image))
            out += [pad] * (rows * cols)
        else:
            out.append(tok)
    return out, spans
