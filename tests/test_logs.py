"""Format of the server's log. Host only."""

import logging
import re
import sys
import unittest

from qwen4_cutile.engine.request import Output
from qwen4_cutile.server.logs import Formatter
from qwen4_cutile.server.openai_api import _logged


def line(name, level, msg, color=False, exc_info=None):
    return Formatter(color).format(logging.LogRecord(name, level, "", 0, msg, (), exc_info))


class LogsTest(unittest.TestCase):
    def test_line(self):
        for name, part in (("qwen4_cutile", "server"), ("qwen4_cutile.qwen4", "model"),
                           ("qwen4_cutile.api", "api   "), ("serve.http", "http  ")):
            self.assertRegex(line(name, logging.INFO, "x"), rf"^\d\d-\d\d \d\d:\d\d:\d\d {part} *\| x$")
        self.assertTrue(line("a", logging.WARNING, "x").endswith("| WARNING: x"))

    def test_color(self):
        for level in (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR):
            text = line("a", level, "x", color=True)
            self.assertIn("\x1b[", text)
            self.assertEqual(re.sub(r"\x1b\[\d+m", "", text), line("a", level, "x"))

    def test_traceback(self):
        try:
            raise ValueError("bad")
        except ValueError:
            self.assertIn("ValueError: bad", line("a", logging.ERROR, "x", exc_info=sys.exc_info()))

    def test_request_summary(self):
        """Also of a request that ended before its first token."""
        got = []
        cb = _logged(got.append, "b2ef6b89", None)
        with self.assertLogs("qwen4_cutile.api", "WARNING") as logs:
            cb(Output("", [], finished=True, finish_reason="error", prompt_tokens=29, error="E: no"))
        self.assertEqual(len(got), 1)
        text = logs.records[0].getMessage()
        self.assertTrue(text.startswith("b2ef6b89 error  | in     29 (cached      0) | out     0 |"), text)
        self.assertTrue(text.endswith(" | E: no"), text)


if __name__ == "__main__":
    unittest.main()
