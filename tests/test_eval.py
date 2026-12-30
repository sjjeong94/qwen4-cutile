"""The parts of bench/eval.py that decide what counts as right."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "bench"))     # (it imports bench/coding.py)
spec = importlib.util.spec_from_file_location("bench_eval", Path(__file__).parent.parent / "bench" / "eval.py")
ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev             # (dataclass looks its module up)
spec.loader.exec_module(ev)


class AnswerTest(unittest.TestCase):
    def test_formats(self):
        for text in ("Answer: C", "so\n\n**Answer: C**", "**Answer:** C", "Answer: (C)", "Answer: $C$", "The answer is C.",
                     "Answer: $\\boxed{C}$", "정답: C", "**정답: C**", "정답은 C입니다", "answer: c", "Answer: C) 5 m"):
            self.assertEqual(ev.answer_of(text, 4), 2, text)

    def test_the_last_one_counts(self):
        self.assertEqual(ev.answer_of("Answer: A? No.\nAnswer: D", 4), 3)

    def test_none(self):
        for text in ("", "I do not know", "Answer: Carbon", "Answer: E", "정답: 없음", "The answer depends"):
            self.assertIsNone(ev.answer_of(text, 4), text)


class QuestionTest(unittest.TestCase):
    Q = ev.Question("q", "Which {one}?", ["w", "x", "y", "z"], 0, "g")

    def test_order_is_fixed_and_differs_between_repeats(self):
        orders = [ev.order_of(self.Q, r) for r in range(8)]
        self.assertEqual(orders, [ev.order_of(self.Q, r) for r in range(8)])
        self.assertGreater(len({tuple(o) for o in orders}), 1)
        self.assertTrue(all(sorted(o) == [0, 1, 2, 3] for o in orders))

    def test_prompt(self):
        text = ev.prompt_of(self.Q, [2, 0, 3, 1], ev.ENGLISH)
        self.assertIn("one of A, B, C, D.", text)
        self.assertTrue(text.endswith("Which {one}?\n\nA) y\nB) w\nC) z\nD) x"))


class ResultsTest(unittest.TestCase):
    def test_wilson(self):
        low, high = ev.wilson(0.5, 100)
        self.assertAlmostEqual(low, 0.404, 3)
        self.assertAlmostEqual(high, 0.596, 3)
        self.assertLess(ev.wilson(1.0, 20)[0], 0.85)

    def test_a_line_that_was_not_finished(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.jsonl"
            path.write_text(json.dumps({"set": "gpqa"}) + "\n" + json.dumps({"id": "a"}) + '\n{"id": "b')
            self.assertEqual(ev.read(path), ({"set": "gpqa"}, [{"id": "a"}]))


if __name__ == "__main__":
    unittest.main()
