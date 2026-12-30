"""Rotary positions of prompts with images, and what the prefix cache compares such prompts by. No GPU needed."""
import unittest

import numpy as np

from qwen4_cutile.engine.prefix_cache import common_blocks
from qwen4_cutile.engine.request import Request, SamplingParams
from qwen4_cutile.model.mrope import ImageSpan, RopePositions

BS = 64


def hf_positions(images, n):
    """Token by token, by the rules of Qwen4MoeModel.get_rope_index (transformers)."""
    out, pos, images = [], 0, {m.start: m for m in images}
    while len(out) < n:
        m = images.get(len(out))
        if m is None:
            out.append((pos, pos, pos))
            pos += 1
        else:
            out += [(pos, pos + r, pos + c) for r in range(m.rows) for c in range(m.cols)]
            pos = max(max(p) for p in out[-m.rows * m.cols :]) + 1
    return np.array(out[:n])


def request(ids, images=()):
    return Request(list(ids), SamplingParams(), lambda out: None, images=list(images))


class RopePositionsTest(unittest.TestCase):
    CASES = {"none": [], "one": [(5, 3, 7)], "at the start": [(0, 6, 2)], "one token": [(9, 1, 1)],
             "tall, wide, side by side": [(4, 20, 3), (70, 2, 30), (130, 4, 4), (146, 5, 5)]}

    def test_as_transformers(self):
        for name, spans in self.CASES.items():
            images = [ImageSpan(*s, b"") for s in spans]
            rope, want = RopePositions(images), hf_positions(images, 300)
            np.testing.assert_array_equal(rope.at(np.arange(300)), want, name)
            some = np.random.default_rng(0).integers(0, 300, 50)       # in any order, as single steps ask for them
            np.testing.assert_array_equal(rope.at(some), want[some], name)

    def test_text_requests_have_none(self):
        self.assertIsNone(request([1, 2, 3]).rope)


class KeysTest(unittest.TestCase):
    IDS = [1] * 70 + [9] * 120 + [2] * 200       # the image: 70 to 189, in blocks 1 and 2

    def shared(self, a, b):
        return common_blocks(request(self.IDS, a).keys(BS), request(self.IDS, b).keys(BS))

    def test_images(self):
        cat, dog = [ImageSpan(70, 10, 12, b"cat")], [ImageSpan(70, 10, 12, b"dog")]
        self.assertEqual(self.shared(cat, cat), len(self.IDS) // BS)
        self.assertEqual(self.shared(cat, dog), 1)      # only the block before the image
        self.assertEqual(self.shared(cat, [ImageSpan(70, 12, 10, b"cat")]), 1)      # other positions
        self.assertEqual(self.shared(cat, []), 1)

    def test_second_image(self):
        first = ImageSpan(0, 2, 5, b"cat")
        self.assertEqual(self.shared([first, ImageSpan(200, 5, 5, b"a")], [first, ImageSpan(200, 5, 5, b"b")]), 3)


if __name__ == "__main__":
    unittest.main()
