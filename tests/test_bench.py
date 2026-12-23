"""The comparison of bench/run.py with its baseline."""

import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench_run", Path(__file__).parent.parent / "bench" / "run.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


class CompareTest(unittest.TestCase):
    BASE = {"values": {"ttft_512": 0.4, "decode": 100.0}, "tokens": {"ttft_512": "a", "decode": "b"}}

    def problems(self, ttft=0.4, decode=100.0, tokens="b"):
        new = {"values": {"ttft_512": ttft, "decode": decode}, "tokens": {"ttft_512": "a", "decode": tokens}}
        return bench.compare(self.BASE, new, 0.1)[1]

    def test_faster_or_within_the_tolerance(self):
        self.assertEqual(self.problems(), [])
        self.assertEqual(self.problems(ttft=0.2, decode=200.0), [])
        self.assertEqual(self.problems(ttft=0.43, decode=92.0), [])

    def test_slower(self):
        self.assertEqual(len(self.problems(ttft=0.5)), 1)      # a time: more is slower
        self.assertEqual(len(self.problems(decode=80.0)), 1)   # a rate: less is slower

    def test_changed_tokens(self):
        self.assertEqual(self.problems(tokens="c"), ["decode: output tokens changed"])

    def test_a_missing_measurement(self):
        new = {"values": {"decode": 100.0}, "tokens": {"decode": "b"}}
        self.assertEqual(bench.compare(self.BASE, new, 0.1)[1], ["ttft_512 was not measured"])


if __name__ == "__main__":
    unittest.main()
