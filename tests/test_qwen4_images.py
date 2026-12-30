"""Questions about images on the whole engine and real weights (~1 min). Run it in a process of its own: an engine keeps its
memory. The picture with text comes from bench/qwen4_vision_golden.py; without it that test is skipped."""
import os
import threading
import time
import unittest

import numpy as np

from qwen4_cutile.chat_template import ChatTemplate
from qwen4_cutile.engine.request import Request, SamplingParams, Status
from qwen4_cutile.model.mrope import Image, place_images
from qwen4_cutile.model.registry import tokenizer_dir
from tests import test_small_cache

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")
GOLDEN = "bench/results/qwen4-vision-golden.npz"
RED, GREEN, BLUE = (230, 20, 20), (20, 170, 40), (20, 40, 230)


def shapes(left, right, size=(448, 640)):
    """A disc on the left and a square on the right, on white."""
    h, w = size
    y, x = np.mgrid[:h, :w]
    im = np.full((h, w, 3), 255, np.uint8)
    im[(y - h / 2) ** 2 + (x - w / 4) ** 2 < (h / 5) ** 2] = left
    im[(abs(y - h / 2) < h / 5) & (abs(x - 3 * w / 4) < h / 5)] = right
    return im


@unittest.skipUnless(os.path.isdir(MODEL), "no checkpoint")
class ImagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from qwen4_cutile.engine.engine import Engine, EngineConfig
        from qwen4_cutile.runtime import device as dev
        cls.engine = Engine(EngineConfig(MODEL))
        cls.engine.start()
        dev.device().set_current()
        cls.template = ChatTemplate.from_file(tokenizer_dir(MODEL))

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()

    wait, clear = test_small_cache.SmallCacheTest.wait, test_small_cache.SmallCacheTest.clear

    def prompt(self, question, *pictures):
        content = [{"type": "image"}] * len(pictures) + [{"type": "text", "text": question}]
        text = self.template.render([{"role": "user", "content": content}], enable_thinking=False)
        ids = self.engine.tokenizer.encode(text, add_special_tokens=False).ids
        return place_images(ids, self.engine.model_cfg.image_token_id,
                            [(Image(p), *self.engine.vision.grid(*p.shape[:2])) for p in pictures])

    def start(self, prompt, n):
        got, came, errors = [], threading.Semaphore(0), []

        def callback(o):
            got.extend((t, lp) for t, lp, _ in o.logprobs or [])
            errors.extend([o.error] * bool(o.error))
            came.release(n if o.finished else len(o.token_ids))
        ids, images = prompt
        r = Request(ids, SamplingParams(temperature=0.0, max_tokens=n, logprobs=0), callback, images=images)
        self.engine.add_request(r)
        return got, came, errors, r

    def ask(self, question, *pictures, n=80):
        """(answer, its tokens and their log probabilities, the request)"""
        a = self.start(self.prompt(question, *pictures), n)
        self.wait(a, n)
        text = self.engine.tokenizer.decode([t for t, _ in a[0]])
        print(f"\n  {question} -> {text!r}", end="")
        return text.lower(), a[0], a[3]

    # (more than 16 tokens after the last whole block: a shorter rest of a prompt is computed in another way than the whole,
    # see gemm.A8_ROWS, for text as well)
    WHAT = ("Which two shapes do you see, and in which colors? Answer in one short sentence, the left one first. "
            "Name the shape and the color of each of them, but nothing else that may be in the picture.")

    def test_shapes(self):
        """What is where; also after the first image is in the prefix cache, which another one of its size must not hit."""
        self.clear()
        count = lambda: self.engine.stats["images"]
        for left, right, words in (RED, BLUE, ("red", "blue")), (GREEN, RED, ("green", "red")):
            before = count()
            text, first, r = self.ask(self.WHAT, shapes(left, right))
            self.assertLess(r.cached_tokens, 64)
            self.assertEqual(count(), before + 1)
            at = [text.find(w) for w in words]
            self.assertTrue(-1 < at[0] < at[1], text)
            self.assertIn("square", text)
            _, again, r = self.ask(self.WHAT, shapes(left, right))
            self.assertGreater(r.cached_tokens, 200)
            self.assertGreater(len(r.prompt_ids) - r.cached_tokens, 16)
            self.assertEqual(count(), before + 1)         # not encoded again
            self.assertEqual(first, again)

    def test_two_images(self):
        text, *_ = self.ask("What color is the disc on the left in the first image, and what color is it in the second? "
                            "Answer with two words.", shapes(BLUE, RED), shapes(GREEN, RED, (320, 512)))
        self.assertTrue(-1 < text.find("blue") < text.find("green"), text)

    @unittest.skipUnless(os.path.exists(GOLDEN), "no picture with text (bench/qwen4_vision_golden.py)")
    def test_text(self):
        text, *_ = self.ask("Read the line of text at the top left.", np.load(GOLDEN)["pixels1"])
        self.assertIn("3.14159", text)

    def test_streams_beside_images(self):
        """Neither changes a bit of the other's output, and the streams go on while a large image is encoded (1.4 s). One token for
        the image: a third request that decodes beside them does change the last bits, whatever its prompt."""
        story = lambda: [self.start(self.prompt(q), 300) for q in ("Write a long story about a lighthouse.",
                                                                   "Explain how a compiler works, in detail.")]
        large = lambda: self.start(self.prompt("Describe the image in one sentence.", shapes(RED, GREEN, (2048, 2048))), 1)
        done = lambda r: r[3].status is Status.FINISHED
        self.clear()
        alone = story()
        while not all(map(done, alone)):
            time.sleep(0.01)
        picture = large()
        self.wait(picture, 1)
        self.clear()
        running = story()
        for r in running:
            self.wait(r, 10)
        beside, pauses, last, seen = large(), [], time.monotonic(), len(running[0][0])
        while not beside[0]:
            now, n = time.monotonic(), len(running[0][0])
            if n > seen:
                pauses.append(now - last)
                last, seen = now, n
            time.sleep(0.002)
        pauses.append(time.monotonic() - last)
        while not all(map(done, running)):
            time.sleep(0.01)
        print(f"\n  longest pause of a stream beside a 2048 x 2048 image: {max(pauses):.2f} s", end="")
        self.assertEqual([r[0] for r in running], [r[0] for r in alone])
        self.assertEqual(beside[0], picture[0])
        self.assertLess(max(pauses), 0.4)


if __name__ == "__main__":
    unittest.main()
