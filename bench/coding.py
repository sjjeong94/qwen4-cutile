"""Programming problems for bench/eval.py: LiveCodeBench's newest, and running the model's programs on their tests.

A program is right if it passes all tests of its problem, as in LiveCodeBench: 6 seconds each (of CPU time here, so that the
server beside it does not count), the output compared line by line, numbers by value.

The programs are the output of a model, so each test is a process of its own (this file as a script) that locks itself up
before it runs the program: Landlock leaves it nothing but reading the Python installation, and seccomp only the system calls
in ALLOWED: no network, no other processes, no signals to them. It needs no root, but Linux 6.12 on x86-64; anywhere else
nothing is run. The expected output is never in that process.
"""

import base64
import ctypes
import io
import json
import os
import pickle
import platform
import re
import resource
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import types
import zlib
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from pathlib import Path

DATA = ("livecodebench/code_generation_lite", "0fe84c3912ea0c4d4a78037083943e8f0c4dd505", "test6.jsonl")
CPU_SECONDS, WALL_SECONDS = 6, 30
MEMORY = 2 << 30                        # bytes of address space
OUTPUT = 64 << 20                       # bytes of output
AT_ONCE = threading.Semaphore(2)        # tests: their memory is beside the server's

PROMPT = ("You will be given a question (problem specification) and will generate a correct Python program that matches the "
          "specification and passes all tests.\n\n### Question:\n{question}\n\n### Format: {how}\n```python\n{code}\n```\n\n"
          "### Answer: (use the provided format with backticks)\n")
WITH_STARTER = ("You will use the following starter code to write the solution to the problem and enclose your code within "
                "delimiters.")
WITH_STDIN = ("Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on the sample "
              "inputs). Enclose your code within delimiters as follows. Ensure that when the python program runs, it reads the "
              "inputs, runs the algorithm and writes output to STDOUT.")
# what LiveCodeBench puts before each program
PRELUDE = """from string import *
from re import *
from datetime import *
from collections import *
from heapq import *
from bisect import *
from copy import *
from math import *
from random import *
from statistics import *
from itertools import *
from functools import *
from operator import *
from io import *
from sys import *
from json import *
from builtins import *
from typing import *
import string, re, datetime, collections, heapq, bisect, copy, math, random, statistics, itertools, functools, operator, io
import sys, json
sys.setrecursionlimit(50000)
"""


# ---------------------------------------------------------------- problems
@dataclass
class Problem:
    id: str
    text: str
    starter: str
    function: str | None                # to call, or None: a program from stdin to stdout
    group: str                          # difficulty
    tests: list = field(repr=False)     # [public, private], as they are in the file

    def prompt(self) -> str:
        return PROMPT.format(question=self.text, how=WITH_STARTER if self.starter else WITH_STDIN,
                             code=self.starter or "# YOUR CODE HERE")


class OnlyText(pickle.Unpickler):
    """The private tests are a pickled string. Anything else in there could run code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"{module}.{name} in the tests")


def unpack_tests(text: str) -> list[dict]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(OnlyText(io.BytesIO(zlib.decompress(base64.b64decode(text)))).load())


def load() -> list[Problem]:
    from huggingface_hub import hf_hub_download
    out = []
    with open(hf_hub_download(DATA[0], DATA[2], repo_type="dataset", revision=DATA[1]), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            out.append(Problem(r["question_id"], r["question_content"].strip(), r["starter_code"],
                               json.loads(r["metadata"]).get("func_name") if r["starter_code"] else None, r["difficulty"],
                               [r["public_test_cases"], r["private_test_cases"]]))
    return out


# ---------------------------------------------------------------- grading
def program_of(text: str) -> str | None:
    """The last block of code in an answer."""
    blocks = re.findall(r"^[ \t]*```[^\n`]*\n(.*?)^[ \t]*```", text, re.DOTALL | re.MULTILINE)
    return blocks[-1] if blocks else None


def same_output(got: str, want: str) -> bool:
    a, b = ([line.strip() for line in t.strip().split("\n")] for t in (got, want))
    return len(a) == len(b) and all(x == y or same_numbers(x, y) for x, y in zip(a, b))


def same_numbers(a: str, b: str) -> bool:
    try:
        return [Decimal(x) for x in a.split()] == [Decimal(x) for x in b.split()]
    except InvalidOperation:
        return False


def run_test(program: str, data: str, function: str | None) -> tuple[str | None, str]:
    """(None or what went wrong, the output: of a function its result as JSON)"""
    with tempfile.TemporaryDirectory(prefix="eval-") as d, AT_ONCE:
        d = Path(d)
        (d / "program").write_text(program, encoding="utf-8", errors="replace")
        (d / "in").write_text(data, encoding="utf-8")
        with (d / "in").open("rb") as stdin, (d / "out").open("wb") as out, (d / "err").open("wb") as err:
            p = subprocess.Popen([sys.executable, "-I", __file__, str(d / "program"), function or ""], stdin=stdin, stdout=out,
                                 stderr=err, cwd="/", start_new_session=True,
                                 env={"LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
            try:
                code = p.wait(WALL_SECONDS)
            except subprocess.TimeoutExpired:
                code = -signal.SIGXCPU
            finally:
                p.kill()
                p.wait()
        errors = (d / "err").read_text(encoding="utf-8", errors="replace")[-2000:].strip()
        if code == JAIL_FAILED:
            raise RuntimeError(f"the program was not run: {errors}")
        if code == -signal.SIGXCPU:
            return "time", ""
        if code:
            last = errors.split("\n")[-1][:200]
            return "memory" if last.startswith("MemoryError") else f"error: {last or f'exit status {code}'}", ""
        return None, (d / "out").read_text(encoding="utf-8", errors="replace")


def grade(problem: Problem, program: str) -> tuple[str | None, int]:
    """(None if it passes all tests, or what went wrong; tests passed)"""
    tests = [t for part in problem.tests for t in unpack_tests(part)]
    if not tests:
        raise RuntimeError(f"{problem.id} has no tests")
    for n, t in enumerate(tests):
        wrong, out = run_test(program, t["input"], problem.function)
        if not wrong:
            if problem.function:
                try:
                    same = json.loads(out) == json.loads(t["output"])
                except json.JSONDecodeError:        # it ended without a result
                    same = False
            else:
                same = same_output(out, t["output"])
            wrong = None if same else "wrong output"
        if wrong:
            return wrong, n
    return None, len(tests)


# ---------------------------------------------------------------- the process of a test
JAIL_FAILED = 97
# x86-64: read, write, open, close, stat, fstat, lstat, poll, lseek, mmap, mprotect, munmap, brk, rt_sigaction, rt_sigprocmask,
# rt_sigreturn, ioctl, pread64, pwrite64, readv, writev, access, pipe, select, sched_yield, mremap, mincore, madvise, dup, dup2,
# nanosleep, getpid, exit, uname, fcntl, getdents, getcwd, readlink, gettimeofday, getrlimit, getrusage, sysinfo, times, getuid,
# getgid, geteuid, getegid, getppid, sigaltstack, arch_prctl, gettid, time, futex, sched_getaffinity, getdents64,
# set_tid_address, clock_gettime, clock_getres, clock_nanosleep, exit_group, get_mempolicy, openat, newfstatat, readlinkat,
# faccessat, pselect6, ppoll, set_robust_list, dup3, pipe2, getcpu, getrandom, membarrier, statx, rseq, close_range, faccessat2
ALLOWED = [*range(0, 26), 27, 28, 32, 33, 35, 39, 60, 63, 72, 78, 79, 89, 96, 97, 98, 99, 100, 102, 104, 107, 108, 110, 131, 158,
           186, 201, 202, 204, 217, 218, 228, 229, 230, 231, 239, 257, 262, 267, 269, 270, 271, 273, 292, 293, 309, 318, 324,
           332, 334, 436, 439]
CLONE, CLONE_THREAD, CLONE3, PRLIMIT = 56, 0x10000, 435, 302


def lock_up(readable: list[str]):
    """From here on the process can only read the directories and files in `readable`, compute, and use its open files."""
    if platform.machine() != "x86_64" or sys.platform != "linux":
        raise OSError("this needs Linux on x86-64")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long

    def check(r):
        if r < 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
        return r

    if check(libc.syscall(444, None, ctypes.c_size_t(0), 1)) < 6:       # landlock_create_ruleset: the version
        raise OSError("this needs Landlock version 6 (Linux 6.12)")
    # all rights on files, TCP, and signals and abstract sockets to other processes
    rules = struct.pack("QQQ", (1 << 16) - 1, 3, 3)
    ruleset = check(libc.syscall(444, rules, ctypes.c_size_t(len(rules)), 0))
    for path in readable:
        if os.path.exists(path):
            fd = os.open(path, os.O_PATH)
            rights = 0b1100 if os.path.isdir(path) else 0b100           # read files and list directories
            check(libc.syscall(445, ruleset, 1, struct.pack("=Qi", rights, fd), 0))
            os.close(fd)
    check(libc.prctl(38, 1, 0, 0, 0))                                   # no new privileges
    check(libc.syscall(446, ruleset, 0))
    os.close(ruleset)

    load, equal, at_least, any_bit, ret = 0x20, 0x15, 0x35, 0x45, 0x06
    allow, kill, refuse, unknown = 0x7FFF0000, 0x80000000, 0x50001, 0x50000 | 38
    code = [(load, 0, 0, 4), (equal, 1, 0, 0xC000003E), (ret, 0, 0, kill),              # x86-64 only
            (load, 0, 0, 0), (at_least, 0, 1, 0x40000000), (ret, 0, 0, kill),           # nor its 32-bit variant
            (equal, 0, 1, CLONE3), (ret, 0, 0, unknown),                                # (libc takes clone instead)
            (equal, 0, 4, CLONE), (load, 0, 0, 16), (any_bit, 0, 1, CLONE_THREAD), (ret, 0, 0, allow), (ret, 0, 0, refuse),
            (equal, 0, 4, PRLIMIT), (load, 0, 0, 16), (equal, 0, 1, 0), (ret, 0, 0, allow), (ret, 0, 0, refuse)]
    for n in ALLOWED:
        code += [(equal, 0, 1, n), (ret, 0, 0, allow)]
    code.append((ret, 0, 0, refuse))
    raw = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *c) for c in code))
    check(libc.prctl(22, 2, struct.pack("HxxxxxxQ", len(code), ctypes.addressof(raw)), 0, 0))


def child(path: str, function: str):
    try:
        source = Path(path).read_text(encoding="utf-8")
        for what, limit in ((resource.RLIMIT_CPU, CPU_SECONDS), (resource.RLIMIT_AS, MEMORY), (resource.RLIMIT_FSIZE, OUTPUT),
                            (resource.RLIMIT_CORE, 0)):
            resource.setrlimit(what, (limit, limit + (what == resource.RLIMIT_CPU)))
        result = os.dup(1)
        module = types.ModuleType("__main__")
        exec(PRELUDE, module.__dict__)
        module.__dict__["__name__"] = "__main__"
        lock_up(["/usr", "/lib", "/lib64", "/etc/ld.so.cache", sys.prefix, sys.base_prefix, os.path.realpath("/proc/self/fd/0")])
    except BaseException as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr, flush=True)
        os._exit(JAIL_FAILED)
    sys.modules["__main__"] = module
    sys.argv = ["program"]
    if not function:
        exec(compile(source, "program", "exec"), module.__dict__)
        return
    args = [json.loads(line) for line in sys.stdin.read().split("\n") if line.strip()]
    sys.stdout = io.StringIO()              # what it prints is not its result
    exec(compile(source, "program", "exec"), module.__dict__)
    space = module.__dict__
    call = getattr(space["Solution"](), function) if "Solution" in space else space[function]
    with os.fdopen(result, "w", encoding="utf-8") as f:
        json.dump(call(*args), f)


if __name__ == "__main__":
    child(*sys.argv[1:])
