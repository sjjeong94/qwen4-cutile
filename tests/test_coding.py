"""bench/coding.py: what counts as a right program, and what a program cannot do."""

import base64
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

spec = importlib.util.spec_from_file_location("bench_coding", Path(__file__).parent.parent / "bench" / "coding.py")
coding = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = coding         # (dataclass looks its module up)
spec.loader.exec_module(coding)


def problem(*tests, function=None):
    text = json.dumps([{"input": i, "output": o} for i, o in tests])
    return coding.Problem("p", "", "", function, "easy", [text, "[]"])


class TextTest(unittest.TestCase):
    def test_the_last_block_counts(self):
        self.assertEqual(coding.program_of("a\n```python\nx = 1\n```\nthen\n```python\nx = 2\n```\n"), "x = 2\n")
        self.assertIsNone(coding.program_of("no code, `x`"))
        self.assertIsNone(coding.program_of("```python\nnot closed"))

    def test_output(self):
        for a, b, same in (("1 2 \n3\n", "1 2\n3", True), ("1.0", "1", True), ("1\n2", "1 2", False), ("yes", "Yes", False),
                           ("0.3333", "0.3334", False), ("", "0", False)):
            self.assertEqual(coding.same_output(a, b), same, (a, b))

    def test_private_tests(self):
        pack = lambda x: base64.b64encode(zlib.compress(pickle.dumps(x))).decode()
        self.assertEqual(coding.unpack_tests(pack('[{"input": "1"}]')), [{"input": "1"}])
        with self.assertRaises(pickle.UnpicklingError):
            coding.unpack_tests(pack(os.getcwd))


class GradeTest(unittest.TestCase):
    SUM = problem(("1 2\n", "3\n"), ("5 6\n", "11"))

    def test_programs(self):
        for program, wrong, passed in (
                ("a, b = map(int, input().split())\nprint(a + b)", None, 2),
                ("import sys\ndef main():\n    print(sum(map(int, sys.stdin.read().split())))\nif __name__ == '__main__':\n    main()",
                 None, 2),
                ("print(sum(map(int, open(0).read().split())))\nexit()", None, 2),
                ("print(sum(map(int, open('/dev/stdin').read().split())))", None, 2),
                ("import numpy as np\nprint(np.array(input().split(), dtype=int).sum())", None, 2),
                ("print(3)", "wrong output", 1),
                ("print(1 / 0)", "error: ZeroDivisionError: division by zero", 0),
                ("print(", "error: SyntaxError: '(' was never closed", 0),
                ("x = [0] * 10**9", "memory", 0)):
            self.assertEqual(coding.grade(self.SUM, program), (wrong, passed), program)

    def test_deep_recursion_in_a_thread(self):
        program = ("import sys, threading\nsys.setrecursionlimit(10**6)\nthreading.stack_size(1 << 28)\n"
                   "def f(n): return 0 if n == 0 else 1 + f(n - 1)\ndef main(): print(f(100000))\n"
                   "t = threading.Thread(target=main); t.start(); t.join()")
        self.assertEqual(coding.grade(problem(("", "100000")), program), (None, 1))

    def test_time(self):
        self.assertEqual(coding.grade(self.SUM, "while True: pass"), ("time", 0))

    def test_function(self):
        p = problem(("[1, 2]\n3", "[4, 5]"), function="add")
        self.assertEqual(coding.grade(p, "class Solution:\n    def add(self, v: List[int], k: int):\n        print('x')\n"
                                         "        return tuple(a + k for a in v)"), (None, 1))
        self.assertEqual(coding.grade(p, "class Solution:\n    def add(self, v, k): return v"), ("wrong output", 0))


class JailTest(unittest.TestCase):
    def refused(self, statement, error="PermissionError"):
        wrong, out = coding.run_test(f"import os, socket, subprocess, signal, ctypes\n{statement}\nprint('done')", "", None)
        self.assertIsNotNone(wrong, statement)
        self.assertIn(error, wrong, statement)

    def test_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "file"
            path.write_text("secret")
            path.chmod(0o600)
            for s in (f"open({str(path)!r}).read()", f"open({str(path)!r}, 'w')", f"os.remove({str(path)!r})",
                      f"os.chmod({str(path)!r}, 0o777)", f"os.utime({str(path)!r})", f"os.truncate({str(path)!r}, 0)",
                      f"os.listdir({str(Path.home())!r})", "open('/tmp/eval-new', 'w')", "open('/proc/self/environ')"):
                self.refused(s)
            self.assertEqual((path.read_text(), path.stat().st_mode & 0o777), ("secret", 0o600))

    def test_network_and_processes(self):
        other = subprocess.Popen(["sleep", "60"])
        try:
            for s in ("socket.socket()", "socket.socket(socket.AF_UNIX)", "socket.socketpair()", "os.fork()", "os.system('true') and 1/0",
                      "subprocess.run(['/usr/bin/true'])", "os.execv('/usr/bin/true', ['true'])",
                      f"os.kill({other.pid}, signal.SIGKILL)", f"os.setpriority(os.PRIO_PROCESS, {other.pid}, 19)"):
                self.refused(s, "ZeroDivisionError" if "system" in s else "PermissionError")
            self.assertIsNone(other.poll())
        finally:
            other.kill()
            other.wait()

    def test_much_output(self):
        wrong, _ = coding.run_test("while True: print('x' * 10**6)", "", None)
        self.assertIsNotNone(wrong)


if __name__ == "__main__":
    unittest.main()
