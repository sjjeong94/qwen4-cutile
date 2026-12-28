"""--kv-offload with the real model: the output of a request, and of the next turn, which goes on from its last state,
does not depend on where the KV blocks are (GPU, host memory, or some in each). The same format (fp8 or NVFP4) in both
places, so that the values are the same. And the buffers for the blocks in host memory are part of what
--gpu-memory-utilization limits. Skipped without the checkpoint. Run each class in a process of its own: an engine keeps
its memory."""
import os
import threading
import unittest

from qwen4_cutile.engine.engine import Engine, EngineConfig
from qwen4_cutile.engine.request import Request, SamplingParams
from qwen4_cutile.runtime import device as dev
from tests.test_small_cache import gpu_memory

MODEL = os.environ.get("SERVE_QWEN4_MODEL", os.path.join(os.path.dirname(__file__), "..", "models", "Qwen4-35B-A3B"))
SOURCE = os.path.join(os.path.dirname(__file__), "..", "src", "qwen4_cutile", "model", "qwen4.py")


@unittest.skipUnless(os.path.isdir(MODEL), "no checkpoint")
class KvOffloadTest(unittest.TestCase):
    KV = "fp8"

    def test_same_tokens_wherever_the_blocks_are(self):
        engine = Engine(EngineConfig(MODEL, max_model_len=16384, num_kv_blocks=128, kv_cache_dtype=self.KV,
                                     kv_offload=True, prefix_cache_slots=2, gpu_memory_utilization=0.75))
        engine.start()
        pool, first = engine.pool, engine.config.num_kv_blocks
        with open(SOURCE) as f:
            ids = engine.tokenizer.encode(f.read()).ids
        alloc, used = pool.alloc, set()

        def run(n, place):
            """place: blocks of the two requests that go to the GPU (the rest: host memory)."""
            used.clear()
            while engine.call(engine.prefix.evict_one):
                pass

            def put(k, long=False):
                near = min(k, max(0, place - len(used)))
                got = pool.gpu.alloc(near) + [b + first for b in pool.host.alloc(k - near)]
                used.update(got)
                return got
            pool.alloc = put
            a = turn(ids[:n])
            b = turn(ids[:n] + a.output_ids + ids[n : n + 30])
            self.assertGreater(b.cached_tokens, n)       # the state after a part of the answer
            return a.output_ids + b.output_ids, sum(b < first for b in used), sum(b >= first for b in used)

        def turn(prompt):
            done, errors = threading.Event(), []

            def cb(o):
                if o.error:
                    errors.append(o.error)
                if o.finished:
                    done.set()
            r = Request(prompt, SamplingParams(temperature=0.0, max_tokens=80, ignore_eos=True), cb)
            engine.add_request(r)
            self.assertTrue(done.wait(120))
            self.assertEqual(errors, [])
            return r

        for n in (500, 6000):          # without and with the indexer's selection; the latter in two prefill chunks
            gpu, host, both = run(n, 10**6), run(n, 0), run(n, n // 128)
            self.assertEqual((gpu[2], host[1]), (0, 0))
            self.assertTrue(both[1] and both[2])
            self.assertEqual(len(gpu[0]), 160)
            self.assertEqual(gpu[0], host[0])
            self.assertEqual(gpu[0], both[0])
        pool.alloc = alloc
        while engine.call(engine.prefix.evict_one):
            pass
        self.assertEqual(len(pool), first + engine.config.num_host_kv_blocks)     # all given back
        dev.sync()
        dev.device().set_current()
        used, limit = gpu_memory(), 0.75 * engine._mem_info()[1] / 2**20
        print(f"\n{used} MiB used, limit {limit:.0f}")
        self.assertLess(used, limit)
        self.assertGreater(used, limit - 512)              # (and it does not waste much of it)


@unittest.skipUnless(os.path.isdir(MODEL), "no checkpoint")
class KvOffloadNvfp4Test(KvOffloadTest):
    KV = "nvfp4"


if __name__ == "__main__":
    unittest.main()
