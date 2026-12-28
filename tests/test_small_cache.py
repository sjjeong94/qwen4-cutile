"""An engine that may use half of the GPU's memory (--gpu-memory-utilization 0.5), which holds a quarter of the experts: it
stays within its limit, and the output does not depend on which experts are on the GPU and what is in free memory.
Skipped without the checkpoint. Run it in a process of its own: an engine keeps its memory."""
import os
import subprocess
import threading
import unittest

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

    def run_all(self, prompts, n, **sampling):
        """[[(token, log probability)]] of these prompts at once."""
        got, done, errors = [[] for _ in prompts], [threading.Event() for _ in prompts], []

        def callback(j):
            def cb(o):
                got[j].extend((t, lp) for t, lp, _ in o.logprobs or [])
                if o.error:
                    errors.append(o.error)
                if o.finished:
                    done[j].set()
            return cb
        for j, ids in enumerate(prompts):
            params = SamplingParams(**{"temperature": 0.0, "max_tokens": n, "ignore_eos": True, "logprobs": 0, **sampling})
            self.engine.add_request(Request(ids, params, callback(j)))
        for d in done:
            self.assertTrue(d.wait(120))
        self.assertEqual(errors, [])
        return got

    def test_the_output_does_not_depend_on_the_cache(self):
        """The same bits again after other prompts. 4,106 tokens: a chunk of 10 tokens at the end, whose GEMMs do not round
        the activations, so that a single value that is not finite would spread to all of them."""
        others = iter(range(9000, 10**6, 1100))
        for n in (40, 2600, 4096 + 10, 9000):
            want = None
            for _ in range(3):
                while self.engine.prefix.evict_one():
                    pass
                got, = self.run_all([self.ids[:n]], 24)
                self.assertTrue(all(lp <= 0 for _, lp in got), (n, got))        # (also not NaN)
                want = want or got
                self.assertEqual(got, want, n)
                at = next(others)
                self.run_all([self.ids[at : at + 900], self.ids[at + 1000 : at + 1060]], 30, temperature=1.0, seed=at)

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
