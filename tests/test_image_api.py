"""Images in chat requests: from data URIs to pixels and to the tokens of the prompt. Host only."""
import asyncio
import base64
import io
import json
import logging
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image as PILImage
from tokenizers import Tokenizer

from qwen4_cutile.chat_template import ChatTemplate
from qwen4_cutile.model.registry import tokenizer_dir
from qwen4_cutile.server import images
from qwen4_cutile.server.http import HTTPError, HTTPRequest
from qwen4_cutile.server.openai_api import OpenAIAPI

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")


def uri(im, fmt="PNG", **kw):
    im = PILImage.fromarray(im) if isinstance(im, np.ndarray) else im
    f = io.BytesIO()
    im.save(f, fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(f.getvalue()).decode()


class FitTest(unittest.TestCase):
    def test_sizes(self):
        for size, want in {(1024, 1024): (32, 32), (1080, 1920): (34, 60), (1000, 50): (36, 2), (3993, 3993): (64, 64), (32, 32): (8, 8), (100, 60): (11, 7),
                           (3000, 4000): (55, 73), (1, 200): (1, 114)}.items():
            self.assertEqual(images.fit(*size, 4096), want, size)

    def test_limits(self):
        rng = np.random.default_rng(0)
        for most in (64, 100, 4096):
            for h, w in np.exp(rng.uniform(0, 9, (3000, 2))).astype(int).tolist():
                if max(h, w) > 200 * min(h, w):
                    self.assertRaises(ValueError, images.fit, h, w, most)
                    continue
                rows, cols = images.fit(h, w, most)
                self.assertTrue(rows >= 1 and cols >= 1 and rows * cols <= most, (h, w, most, rows, cols))


class DecodeTest(unittest.TestCase):
    def setUp(self):
        self.rgb = np.random.default_rng(0).integers(0, 256, (256, 320, 3), np.uint8)

    def test_a_fitting_image_is_not_changed(self):
        for fmt in ("PNG", "WEBP"):
            np.testing.assert_array_equal(images.decode(uri(self.rgb, fmt, **{"lossless": True} if fmt == "WEBP" else {}), 4096), self.rgb)

    def test_scaled_down(self):
        self.assertEqual(images.decode(uri(np.zeros((900, 1300, 3), np.uint8), "JPEG"), 256).shape, (13 * 32, 19 * 32, 3))

    def test_other_kinds_of_pixels(self):
        color = lambda im: images.decode(uri(im), 4096)[128, 128].tolist()
        self.assertEqual(color(PILImage.new("RGBA", (256, 256), (255, 0, 0, 0))), [255] * 3)       # transparent: white
        self.assertEqual(color(PILImage.new("LA", (256, 256), (9, 255))), [9] * 3)
        self.assertEqual(color(PILImage.new("1", (256, 256), 1)), [255] * 3)
        self.assertEqual(color(PILImage.new("P", (256, 256), 0).convert("P")), [0] * 3)
        self.assertEqual(color(PILImage.fromarray(np.full((256, 256), 0x8000, np.uint16))), [128] * 3)

    def test_turned_by_the_camera(self):
        exif = PILImage.Exif()
        exif[0x0112] = 6
        got = images.decode(uri(self.rgb, "PNG", exif=exif), 4096)
        np.testing.assert_array_equal(got, np.rot90(self.rgb, -1))

    def test_errors(self):
        good = uri(self.rgb)
        head, data = good.split(",")
        for url, message in {"http://localhost/x.png": "does not fetch", "file:///etc/passwd": "does not fetch",
                             "data:image/png;base64,@@": "base64", "data:image/png;base64,AAAA": "cannot be read",
                             f"{head},{data[: len(data) // 8 * 4]}": "damaged", uri(np.zeros((1, 201, 3), np.uint8)): "200 times",
                             uri(self.rgb, "BMP"): "cannot be read"}.items():
            with self.assertRaisesRegex(ValueError, message):
                images.decode(url, 4096)
        with mock.patch.object(images, "MAX_PIXELS", 1000), self.assertRaisesRegex(ValueError, "at most"):
            images.decode(good, 4096)


@unittest.skipUnless(os.path.isdir(MODEL), "no checkpoint")
class ChatTest(unittest.TestCase):
    def setUp(self):
        self.added, d = [], tokenizer_dir(MODEL)
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.pad = self.tok.token_to_id("<|image_pad|>")
        self.engine = SimpleNamespace(tokenizer=self.tok, model_cfg=SimpleNamespace(image_token_id=self.pad), running=[], waiting=[],
                                      config=SimpleNamespace(max_model_len=2000, vision=True, max_image_tokens=1024),
                                      add_request=self.added.append, abort=lambda r: None)
        self.api = OpenAIAPI(self.engine, "x", ChatTemplate.from_file(d))

    def chat(self, *messages, **body):
        """-> the request that the engine gets"""
        req = HTTPRequest("POST", "", "", {}, json.dumps({"messages": messages, "stream": True, **body}).encode())
        with mock.patch.object(logging.getLogger("qwen4_cutile.api"), "disabled", True):
            asyncio.run(self.api.chat(req))
        return self.added.pop()

    def error(self, message, *messages):
        with self.assertRaisesRegex(HTTPError, message) as e:
            self.chat(*messages)
        self.assertEqual((e.exception.status, self.added), (400, []))

    @staticmethod
    def user(*parts, role="user", **kw):
        return {"role": role, "content": [p if isinstance(p, dict) else {"type": "text", "text": p} for p in parts], **kw}

    @staticmethod
    def image(rows, cols, color=0):
        return {"type": "image_url", "image_url": {"url": uri(np.full((rows * 32, cols * 32, 3), color, np.uint8))}}

    def test_places(self):
        r = self.chat(self.user("A", self.image(8, 9), "B", self.image(10, 7, 5)), {"role": "assistant", "content": "ok"},
                      self.user(self.image(8, 8, 9)))
        self.assertEqual([(m.rows, m.cols, int(m.image.pixels[0, 0, 0])) for m in r.images], [(8, 9, 0), (10, 7, 5), (8, 8, 9)])
        self.assertEqual(r.prompt_ids.count(self.pad), 72 + 70 + 64)
        for m in r.images:
            self.assertEqual(set(r.prompt_ids[m.start : m.end]), {self.pad})
            around = [self.tok.id_to_token(r.prompt_ids[i]) for i in (m.start - 1, m.end)]
            self.assertEqual(around, ["<|vision_start|>", "<|vision_end|>"])

    def test_the_next_turn(self):
        """The same data gives the same image, also after the encoder has seen it; what was not used for long goes."""
        a, b = self.image(8, 9), self.image(8, 9, 1)
        first = self.chat(self.user(a, "A")).images[0]
        first.image.embeds, first.image.pixels = np.zeros((72, 1), np.uint16), None
        with mock.patch.object(images, "decode", wraps=images.decode) as decode:
            r = self.chat(self.user(a, "A"), {"role": "assistant", "content": "ok"}, self.user(b, a))
            self.assertEqual(decode.call_count, 1)
        self.assertIs(r.images[0].image, first.image)
        self.assertIs(r.images[2].image, first.image)
        self.assertEqual((r.images[0].rows, r.images[0].cols), (8, 9))
        self.assertNotEqual(r.images[1].digest, first.digest)
        with mock.patch.object(images.RecentImages, "MAX_TOKENS", 150):
            self.chat(self.user(self.image(8, 9, 2)))           # b was used before a
        self.assertEqual(self.api.recent.tokens, 144)
        self.assertIs(self.chat(self.user(a)).images[0].image, first.image)
        self.assertIsNot(self.chat(self.user(b)).images[0].image, r.images[1].image)

    def test_text_parts_are_as_before(self):
        self.assertEqual(self.chat(self.user("A", "B")).prompt_ids, self.chat({"role": "user", "content": "AB"}).prompt_ids)

    def test_image_of_a_tool(self):
        call = {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        r = self.chat(self.user("x"), {"role": "assistant", "content": None, "tool_calls": [call]},
                      self.user(self.image(8, 8), role="tool", tool_call_id="a"))
        self.assertEqual(len(r.images), 1)

    def test_errors(self):
        im = self.image(8, 8)
        self.error("must not contain", self.user("<|image_pad|>"))
        self.error("must not contain", self.user(im, "<|image_pad|>"))
        self.error("image 2: .*does not fetch", self.user(im, {"type": "image_url", "image_url": {"url": "https://x/y.png"}}))
        self.error("'url'", self.user({"type": "image_url"}))
        self.error("system message", self.user(im, role="system"))
        self.error("first 2 of 3 images", *[self.user(self.image(32, 32, i)) for i in range(3)])
        self.engine.config.vision = False
        self.error("takes no images", self.user(im))


if __name__ == "__main__":
    unittest.main()
