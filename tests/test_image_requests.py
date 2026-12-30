"""Requests with images in the engine, with the fake model of test_drafts and a fake encoder. Host only."""
import unittest
from types import SimpleNamespace

import numpy as np

from qwen4_cutile.engine import engine as E
from qwen4_cutile.engine.engine import Engine
from qwen4_cutile.model.mrope import Image, place_images
from tests import test_drafts

PAD = 999


def image(rows, cols, color=0):
    return Image(np.full((32 * rows, 32 * cols, 3), color, np.uint8)), rows, cols


class PlaceImagesTest(unittest.TestCase):
    def test_places(self):
        a, b = image(2, 3), image(1, 2, 7)
        ids, spans = place_images([1, PAD, 2, PAD, 3], PAD, [a, b])
        self.assertEqual(ids, [1] + [PAD] * 6 + [2] + [PAD] * 2 + [3])
        self.assertEqual([(m.start, m.end, m.image) for m in spans], [(1, 7, a[0]), (8, 10, b[0])])
        self.assertNotEqual(spans[0].digest, spans[1].digest)
        for ids in [1, 2], [PAD, PAD, PAD]:
            self.assertRaises(ValueError, place_images, ids, PAD, [a, b])


class ImageRequestTest(test_drafts.FakeEngineTest):

    def engine(self, **kw):
        m = super().engine(**kw)
        self.e.stats["images"], self.encoded, self.runs, self.during = 0, [], [], 0

        def encode(images, between):
            self.encoded += [p.shape for p in images]
            self.runs.append(len(images))
            for _ in range(26):
                m.now += 0.05
                n = len(m.steps)
                between()
                self.during += len(m.steps) - n
            return [np.arange(p.shape[0] // 32 * (p.shape[1] // 32), dtype=np.uint16)[:, None] for p in images]
        self.e.vision = SimpleNamespace(encode=encode)
        return m

    def with_image(self, before, img, after, max_tokens=5):
        ids, spans = place_images([5] * before + [PAD] + [6] * after, PAD, [img])
        r = self.request(ids, max_tokens)
        r.images = spans
        r.__post_init__()
        return r

    def test_rows_of_a_step(self):
        """Embeddings go to the tokens' rows, in a chunk that has a part of the image, and one position earlier for the MTP."""
        self.engine()
        r = self.with_image(10, image(4, 5), 10)            # positions 10 to 29
        r.images[0].image.embeds = np.arange(20)[:, None]
        rows = lambda *a, **kw: [(at, e[:, 0].tolist()) for at, e in Engine._seq(r, *a, **kw).embeds]
        self.assertEqual(rows([0] * 40, 0), [(10, list(range(20)))])
        self.assertEqual(rows([0] * 8, 25), [(0, [15, 16, 17, 18, 19])])
        self.assertEqual(rows([0] * 8, 8, ahead=1), [(1, list(range(7)))])
        self.assertEqual(rows([0] * 5, 30), [])

    def test_when_it_is_encoded(self):
        """With the first step that has a token of it, or the one before it (the MTP reads one ahead)."""
        self.engine()
        r = self.with_image(10, image(4, 5), 10)
        for cached, n, new in (0, 9, 0), (0, 10, 1), (29, 5, 1), (30, 5, 0):
            r.num_cached = cached
            self.assertEqual(len(Engine._new_images([(r, n), (r, n)])), new, (cached, n))

    def test_streams_go_on(self):
        """Others decode while an image is encoded, and every output is what it is alone."""
        m = self.engine(spare=16)
        reqs = self.random_requests(4, tokens=(120, 150)) + [self.with_image(30, image(8, 8), 20), self.with_image(3, image(1, 1), 0)]
        self.run_all(reqs, [0, 0, 0, 0, 5, 9])
        self.assertEqual(self.encoded, [(256, 256, 3), (32, 32, 3)])
        self.assertGreater(self.during, 20)
        self.assertTrue(all(r.images[0].image.pixels is None for r in reqs[4:]))
        self.assertEqual(m.prompts, [])

    def test_groups(self):
        """Images of a step are encoded together, up to the tokens of the largest image that is possible."""
        self.engine()
        self.e.config.max_image_tokens = 64
        sizes = (4, 4), (4, 8), (1, 1), (8, 8), (2, 2), (1, 5)      # room: 16, 32, 16 | 64 | 16, 16
        spans = [place_images([PAD], PAD, [image(*s, i)])[1][0] for i, s in enumerate(sizes)]
        groups = self.e._image_groups(spans)
        self.assertEqual([[(m.rows, m.cols) for m in g] for g in groups], [list(sizes[:3]), [sizes[3]], list(sizes[4:])])
        self.assertEqual(self.e._image_groups([]), [])
        self.e._encode(spans)
        self.assertEqual(self.runs, [3, 1, 2])
        for m in spans:
            self.assertEqual((len(m.image.embeds), m.image.pixels), (m.rows * m.cols, None))

    def test_an_image_at_the_end(self):
        """Only its last token is left to compute after a prefix cache hit: the image is encoded before that step."""
        self.engine()
        r = self.with_image(1, image(8, 8), 0)
        other = self.request([1] * 5, 50)
        r.num_cached = r.num_tokens - 1
        r.slot, r.blocks, r.status = self.e.free_slots.popleft(), self.e.pool.alloc(2), E.Status.RUNNING
        self.e.model.state[r.slot] = r.prompt_ids[:-1]
        self.e.running.append(r)
        self.run_all([other])           # (r runs already)
        self.assertEqual(len(self.encoded), 1)
        ids = list(r.prompt_ids)
        for _ in range(5):
            ids.append(test_drafts.next_token(ids))
        self.assertEqual(r.all_ids, ids)

    def test_many_streams(self):
        """More requests that decode than fit into a decode step."""
        self.engine(seqs=24)
        self.run_all(self.random_requests(20, tokens=(60, 80)) + [self.with_image(30, image(8, 8), 20)], [0] * 20 + [5])
        self.assertEqual(len(self.encoded), 1)

    def test_the_prefix_cache_spares_the_encoder(self):
        """The same image again is not encoded; another one of its size is, and does not get the first one's state."""
        self.engine(rows=8)
        for color, n in (1, 1), (1, 1), (2, 2):
            r = self.with_image(64, image(12, 16, color), 70)
            self.run_all([r])
            self.assertEqual((len(self.encoded), r.cached_tokens > 200), (n, color == 1 and r.images[0].image.embeds is None), color)
            self.assertLess(r.cached_tokens if color == 2 else 0, 65)


if __name__ == "__main__":
    unittest.main()
