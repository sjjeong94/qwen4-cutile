"""Images of a request: base64 data URIs to pixels in a size that the vision encoder takes.

Only data in the request itself: the server does not fetch URLs, with which a client could make it read from the network that
it is in."""

import base64
import binascii
import hashlib
import io
import math
import re
from collections import OrderedDict

import numpy as np
from PIL import Image as PILImage
from PIL import ImageOps

from qwen4_cutile.model.mrope import Image

UNIT = 32                       # pixels of a token's side
MIN_TOKENS = 64                 # smaller images are enlarged (shortest_edge in the model's preprocessor_config.json)
MAX_RATIO = 200                 # of the sides, as in transformers
MAX_PIXELS = 100 * 10**6        # as sent: 300 MB when decoded
FORMATS = ("PNG", "JPEG", "WEBP", "GIF")

_DATA_URI = re.compile(r"data:image/[\w.+-]+;base64,", re.I)


def fit(height: int, width: int, max_tokens: int) -> tuple[int, int]:
    """Rows and columns of tokens for an image: about its shape, and its size if that is allowed (as smart_resize in
    transformers)."""
    if max(height, width) > MAX_RATIO * min(height, width):
        raise ValueError(f"an image of {width} x {height} pixels: one side is more than {MAX_RATIO} times the other")
    rows, cols = max(1, round(height / UNIT)), max(1, round(width / UNIT))
    if rows * cols > max_tokens:
        scale = (height * width / (max_tokens * UNIT**2)) ** 0.5
        rows, cols = max(1, int(height / scale / UNIT)), max(1, int(width / scale / UNIT))
    elif rows * cols < MIN_TOKENS:
        scale = (MIN_TOKENS * UNIT**2 / (height * width)) ** 0.5
        rows, cols = math.ceil(height * scale / UNIT), math.ceil(width * scale / UNIT)
    if rows * cols > max_tokens:        # one side is a single token, or the limit is close to MIN_TOKENS
        rows, cols = (rows, max_tokens // rows) if rows < cols else (max_tokens // cols, cols)
    return rows, cols


def decode(url: str, max_tokens: int) -> np.ndarray:
    """uint8 RGB [height, width, 3] of a data URI. Raises ValueError with a message for the client."""
    head = _DATA_URI.match(url)
    if head is None:
        raise ValueError("images have to be data URIs (data:image/png;base64,...): this server does not fetch URLs")
    try:
        data = base64.b64decode(url[head.end():], validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("the image is not valid base64") from None
    try:
        im = PILImage.open(io.BytesIO(data), formats=FORMATS)       # (reads the header only)
    except Exception:  # noqa: BLE001  (whatever a decoder makes of a broken file)
        raise ValueError(f"the image cannot be read; formats: {', '.join(FORMATS)}") from None
    if im.width * im.height > MAX_PIXELS:
        raise ValueError(f"an image of {im.width} x {im.height} pixels; at most {MAX_PIXELS // 10**6} million are possible")
    fit(im.height, im.width, max_tokens)
    try:
        im = ImageOps.exif_transpose(im)                            # as a camera was held; the first frame of a GIF
        if im.has_transparency_data:
            im = im.convert("RGBA")
            im = PILImage.alpha_composite(PILImage.new("RGBA", im.size, "white"), im)
        elif im.mode.startswith("I;16"):                            # (convert() would cut off instead of scaling)
            im = PILImage.fromarray((np.asarray(im) >> 8).astype(np.uint8))
        im = im.convert("RGB")
        rows, cols = fit(im.height, im.width, max_tokens)
        return np.array(im.resize((cols * UNIT, rows * UNIT), PILImage.Resampling.BICUBIC))
    except Exception:  # noqa: BLE001
        raise ValueError("the image is damaged") from None


class RecentImages:
    """The images of the last requests. Each turn of a chat sends all of its images again: the same data gives the same Image,
    with the embeddings if the encoder has seen it. For one thread."""
    MAX_TOKENS = 16384              # of all together: 4 KB each as embeddings, 3 KB as pixels

    def __init__(self):
        self.images: OrderedDict[bytes, Image] = OrderedDict()      # by hash of the URL, the last used at the end
        self.tokens = 0

    @staticmethod
    def _tokens(image: Image) -> int:
        return image.shape[0] * image.shape[1] // UNIT**2

    def get(self, url: str, max_tokens: int) -> Image:
        """The image of a data URI. Raises ValueError as `decode`."""
        key = hashlib.sha256(url.encode("utf-8", "surrogatepass")).digest()
        image = self.images.get(key)
        if image is None:
            image = self.images[key] = Image(decode(url, max_tokens))
            self.tokens += self._tokens(image)
        self.images.move_to_end(key)
        while self.tokens > self.MAX_TOKENS:
            self.tokens -= self._tokens(self.images.popitem(last=False)[1])
        return image
