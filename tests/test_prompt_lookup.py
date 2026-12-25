"""Prompt lookup (engine/prompt_lookup.py) against a plain search. Host only."""

import random
import unittest

from qwen4_cutile.engine.prompt_lookup import PromptLookup


def search(ids):
    """PromptLookup.find, token by token."""
    best = 0, 0
    for pos in range(PromptLookup.MIN, len(ids)):
        k = 0
        while k < min(pos, PromptLookup.LONGEST) and ids[pos - 1 - k] == ids[-1 - k]:
            k += 1
        if k >= max(best[0], PromptLookup.MIN):
            best = k, pos
    return best


class PromptLookupTest(unittest.TestCase):
    def test_finds_the_longest_latest_match(self):
        rng = random.Random(0)
        found = 0
        for _ in range(300):
            vocab = rng.choice((2, 3, 30, 1000))
            ids = [rng.randrange(vocab) for _ in range(rng.randrange(1, 100))]
            for _ in range(rng.randrange(3)):            # repeat a part
                a = rng.randrange(len(ids))
                ids += ids[a : a + rng.randrange(1, 50)]
            n = rng.randrange(len(ids) + 1)
            lookup = PromptLookup(ids[:n])
            while n < len(ids):                          # a few tokens per step
                m = rng.randrange(1, 17)
                lookup.extend(ids[n : n + m])
                n += m
            self.assertEqual(lookup.find(), search(ids))
            found += search(ids)[0] > 0
        self.assertGreater(found, 100)

    def test_draft_continues_the_copy(self):
        text = list(range(100, 200))
        lookup = PromptLookup(text + [1, 2, 3] + text[10:17])
        self.assertEqual(lookup.draft(15), [])           # 7 tokens match
        lookup.extend(text[17:18])
        self.assertEqual(lookup.draft(15), text[18:25])  # a short match: half of the drafts
        lookup.extend(text[18:26])
        self.assertEqual(lookup.draft(15), text[26:41])

    def test_draft_repeats_a_period(self):
        lookup = PromptLookup([9, 9, 9] + [1, 2, 3] * 8)
        self.assertEqual(lookup.draft(7), [1, 2, 3, 1, 2, 3, 1])


if __name__ == "__main__":
    unittest.main()
