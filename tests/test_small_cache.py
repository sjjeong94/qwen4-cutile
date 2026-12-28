"""An engine that may use half of the GPU's memory (--gpu-memory-utilization 0.5), which holds a quarter of the experts: it
stays within its limit, and the output does not depend on which experts are on the GPU and what is in free memory.
Skipped without the checkpoint. Run it in a process of its own: an engine keeps its memory."""
import os
import subprocess
import threading
import unittest
from unittest import mock

from qwen4_cutile.engine.engine import Engine, EngineConfig
from qwen4_cutile.engine.request import Request, SamplingParams
from qwen4_cutile.runtime import device as dev

ROOT = os.path.join(os.path.dirname(__file__), "..")
MODEL = os.environ.get("SERVE_QWEN4_MODEL", os.path.join(ROOT, "models", "Qwen4-35B-A3B"))


def gpu_memory() -> int:
    """MiB of GPU memory that this process has: the most it had since the engine started, as the pool keeps it."""
    out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                  text=True)
    return next(int(mem) for pid, mem in (line.split(",") for line in out.splitlines()) if int(pid) == os.getpid())


@unittest.skipUnless(os.path.isdir(MODEL), "no checkpoint")
class SmallCacheTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine(EngineConfig(MODEL, gpu_memory_utilization=0.5))
        cls.engine.start()
        dev.device().set_current()
        cls.limit = 0.5 * cls.engine._mem_info()[1] / 2**20       # MiB
        with open(os.path.join(ROOT, "src", "qwen4_cutile", "model", "qwen4.py")) as f:
            cls.ids = cls.engine.tokenizer.encode(f.read()).ids

    @classmethod
    def tearDownClass(cls):
        cls.engine.shutdown()

    def start(self, ids, n, **sampling):
        """A request: (its [(token, log probability)] so far, a semaphore for each of them, [the error])."""
        got, came, errors = [], threading.Semaphore(0), []

        def callback(o):
            got.extend((t, lp) for t, lp, _ in o.logprobs or [])
            errors.extend([o.error] * bool(o.error))
            came.release(n if o.finished else len(o.token_ids))
        params = {"temperature": 0.0, "max_tokens": n, "ignore_eos": True, "logprobs": 0, **sampling}
        self.engine.add_request(Request(ids, SamplingParams(**params), callback))
        return got, came, errors

    def wait(self, request, n):
        """For n more tokens (or its end)."""
        for _ in range(n):      # (32,000 tokens take 2 minutes and more where PCIe is slow)
            self.assertTrue(request[1].acquire(timeout=600))
        self.assertEqual(request[2], [])

    def run_all(self, prompts, n, **sampling):
        """[[(token, log probability)]] of these prompts at once."""
        requests = [self.start(ids, n, **sampling) for ids in prompts]
        for r in requests:
            self.wait(r, n)
        return [got for got, *_ in requests]

    def clear(self):
        """Empty the prefix cache."""
        while self.engine.call(self.engine.prefix.evict_one):
            pass

    def test_the_output_does_not_depend_on_the_cache(self):
        """The same bits again after other prompts. 4,106 tokens: a chunk of 10 tokens at the end, whose GEMMs do not round
        the activations, so that a single value that is not finite would spread to all of them."""
        others = iter(range(9000, 10**6, 1100))
        for n in (40, 2600, 4096 + 10, 9000):
            want = None
            for _ in range(3):
                self.clear()
                got, = self.run_all([self.ids[:n]], 24)
                self.assertTrue(all(lp <= 0 for _, lp in got), (n, got))        # (also not NaN)
                want = want or got
                self.assertEqual(got, want, n)
                at = next(others)
                self.run_all([self.ids[at : at + 900], self.ids[at + 1000 : at + 1060]], 30, temperature=1.0, seed=at)

    def test_streams_beside_prompts(self):
        """Prompts that come while others decode: neither changes a bit of the other's output. Those decode between the
        layers of the prompts' steps."""
        streams, prompts = [self.ids[:50], self.ids[3000:3070]], [self.ids[5000:5700], self.ids[9000:15000]]
        self.clear()
        alone, others = self.run_all(streams, 200), []
        for ids in prompts:
            self.clear()
            others += self.run_all([ids], 1)
        self.clear()
        running, forward, steps = [self.start(ids, 200) for ids in streams], self.engine._forward, []

        def count(plan, between=None):
            steps.append(self.engine._between)
            return forward(plan, between)
        for r in running:
            self.wait(r, 10)
        with mock.patch.object(self.engine, "_forward", count):
            self.assertEqual([got for ids in prompts for got in self.run_all([ids], 1)], others)
        for r in running:
            self.wait(r, 190)
        self.assertGreater(sum(steps), 10)
        self.assertEqual([got for got, *_ in running], alone)

    def test_kv_that_was_in_host_memory(self):
        """The next turn of a chat is the same bits when the KV it goes on from has been in host memory in between."""
        prefix = self.engine.prefix
        for n in (500, 9000):
            got = []
            for move in (False, True):
                self.clear()
                first, = self.run_all([self.ids[:n]], 100)
                if move:
                    while self.engine.call(prefix.free_blocks):
                        pass
                    self.assertTrue(all(e.host and not e.blocks for e in prefix.entries.values()))
                    self.assertEqual(len(self.engine.pool), self.engine.config.num_kv_blocks)
                    self.run_all([self.ids[20000:29000]], 5)        # (something else in those blocks)
                hits = prefix.hit_tokens
                second, = self.run_all([self.ids[:n] + [t for t, _ in first] + self.ids[n : n + 50]], 60)
                got.append((first, second, prefix.hit_tokens - hits))
            self.assertGreater(got[0][-1], n)       # from the state in the answer
            self.assertEqual(*got)

    def test_within_the_limit(self):
        """After as many requests as there are slots, and a prompt that fills the context."""
        self.run_all([self.ids[700 * j :][: 100 * j + 30] for j in range(16)], 20, temperature=0.8, presence_penalty=0.1)
        self.run_all([(self.ids * 2)[:32000]], 20)
        used = gpu_memory()
        print(f"\n{used} MiB used, limit {self.limit:.0f}")
        self.assertLess(used, self.limit)
        self.assertGreater(used, self.limit - 512)         # (and it does not waste much of it)


if __name__ == "__main__":
    unittest.main()
