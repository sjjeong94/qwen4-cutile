"""Format of the server's log: time, level (unless it is info), part of the server, message."""

import logging
import os
import sys

DIM, RESET = "\x1b[2m", "\x1b[0m"
COLORS = {logging.DEBUG: DIM, logging.WARNING: "\x1b[33m", logging.ERROR: "\x1b[31m", logging.CRITICAL: "\x1b[31m"}
PARTS = {"qwen4": "model", "qwen4_cutile": "server"}      # other loggers: the last part of the name


class Formatter(logging.Formatter):
    def __init__(self, color: bool = False):
        super().__init__(datefmt="%m-%d %H:%M:%S")
        self.color = color

    def formatMessage(self, record):
        part = record.name.rpartition(".")[2]
        head = f"{record.asctime} {PARTS.get(part, part):<6}"
        level = "" if record.levelno == logging.INFO else f"{record.levelname}: "
        if not self.color:
            return f"{head} | {level}{record.message}"
        color = COLORS.get(record.levelno, "")
        return f"{DIM}{head} |{RESET} {color}{level}{record.message}{RESET if color else ''}"

    def usesTime(self):
        return True


def setup(level: str):
    """Log to stderr, with colors if it is a terminal (and NO_COLOR is not set)."""
    handler = logging.StreamHandler()
    handler.setFormatter(Formatter(sys.stderr.isatty() and not os.environ.get("NO_COLOR")))
    logging.basicConfig(level=level.upper(), handlers=[handler])
