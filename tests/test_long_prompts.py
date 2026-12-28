"""Scheduling of prompts that take several steps next to other requests (Engine with a fake model and clock).
Host only."""
import random
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

from qwen4_cutile.engine import engine as E
from qwen4_cutile.engine.prefix_cache import BlockPool
from qwen4_cutile.engine.request import Request, SamplingParams

BUDGET = 1024


class LongPromptTest(unittest.TestCase):
    def engine(self, blocks=2048, share=0.5, slots=8):
        e = self.e = E.Engine.__new__(E.Engine)
        e.config = E.EngineConfig(model_dir="", max_num_seqs=slots, max_num_batched_tokens=BUDGET, speculative=False,
                                  num_kv_blocks=blocks, eos_token_ids=(), long_prompt_share=share)
        e.stats = dict.fromkeys(("steps", "prompt_tokens", "generated_tokens"), 0)
        e.cache, e.pool, e.prefix = SimpleNamespace(reset_slot=lambda s: None), BlockPool(blocks), None
        e.free_slots, e.spare_slots, e.copies, e.waiting, e.running = deque(range(slots)), (), {}, deque(), []
        self.now, self.steps, self.ends, self.preempted = 0.0, [], {}, 0
        self.times = {}         # of each request's tokens

        def step(seqs, *a, between=None, **k):        # 1 ms per token, and 5 ms
            self.steps.append({s.slot: len(s.tokens) for s in seqs})
            n = sum(self.steps[-1].values())
            self.assertLessEqual(n, BUDGET)
            for layer in range(40):
                self.now += (0.005 + 0.001 * n) / 40
                if between is not None and layer < 39:
                    between()
            return SimpleNamespace(logits=None)
        e.model, e.model_cls = SimpleNamespace(step=step), SimpleNamespace(decode_tokens=16)
        e._sample = lambda logits, rows: ([5] * len(rows), [None] * len(rows))
        preempt = e._preempt

        def counted(r):
            self.preempted += 1
            preempt(r)
        e._preempt = counted
        for name, new in (("ForwardBatch", lambda seqs, bs: seqs), ("time", SimpleNamespace(monotonic=lambda: self.now))):
            p = mock.patch.object(E, name, new)
            p.start()
            self.addCleanup(p.stop)
        return e

    def add(self, tokens, max_tokens=1):
        def done(out):
            self.assertIsNone(out.error)
            self.times.setdefault(r.id, []).append(self.now)
            if out.finished:
                self.ends[r.id] = self.now
        r = Request([7] * tokens, SamplingParams(max_tokens=max_tokens), done)
        r.detok = SimpleNamespace(add=lambda ids: "", flush=lambda: "", stopped=False)
        self.e.waiting.append(r)
        return r

    def drain(self, limit=20000):
        while self.e.waiting or self.e.running:
            self.e.step()
            limit -= 1
            self.assertGreater(limit, 0, "engine does not finish")
        self.assertEqual(len(self.e.pool), self.e.config.num_kv_blocks)

    def test_alone_it_runs_as_before(self):
        self.engine()
        self.add(5 * BUDGET + 100)
        self.drain()
        self.assertEqual([sum(s.values()) for s in self.steps], [BUDGET] * 5 + [100])

    def test_short_requests_do_not_wait_for_it(self):
        self.engine()
        long = self.add(100 * BUDGET)
        for _ in range(10):
            self.e.step()
        start, shorts = self.now, [self.add(50, 100) for _ in range(3)]
        self.drain()
        # 100 decode steps of 8 ms take 0.8 s, with as much time for the long prompt; it needs 100 s
        for r in shorts:
            self.assertLess(self.ends[r.id] - start, 3.5)
        self.assertLess(self.ends[long.id], 100 * 1.029 + 2)

    def test_share_of_the_time(self):
        for share in (0.25, 0.5):
            self.engine(share=share)
            self.add(40 * BUDGET)
            self.add(10, 10**6)                   # decodes all the time
            chunks = seen = 0
            while chunks < 40:
                self.e.step()
                chunks += sum(sum(s.values()) > 500 for s in self.steps[seen:])
                seen = len(self.steps)
            self.assertAlmostEqual(40 * 1.029 / self.now, share, delta=0.05)

    def test_streams_do_not_pause_for_a_prompt(self):
        """Not for a long one, nor for shorter ones, which come one after the other."""
        self.engine()
        streams = [self.add(10, 400) for _ in range(3)]
        for _ in range(3):
            self.e.step()
        self.add(5 * BUDGET)
        while len(self.ends) < 4:
            if not self.e.waiting:
                self.add(1000)
            self.e.step()
        self.drain()
        for r in streams:
            t = self.times[r.id]
            self.assertLess(max(b - a for a, b in zip(t, t[1:])), E.Engine.PAUSE + 0.026 + 0.008 + 0.001)

    def test_streams_without_blocks_to_spare(self):
        """They wait for the end of the prefill step if they need a block."""
        self.engine(blocks=20)
        streams = [self.add(60, 100) for _ in range(2)]
        self.e.step()
        self.add(BUDGET)
        self.drain()
        self.assertEqual(self.preempted, 0)
        for r in streams:
            t = self.times[r.id]
            self.assertEqual(len(t), 100)
            waits = [b - a for a, b in zip(t, t[1:]) if b - a > 0.2]
            self.assertEqual(len(waits), 1)
            self.assertAlmostEqual(waits[0], 0.7, delta=0.05)           # after three steps between the layers

    def test_stream_of_short_prompts_does_not_starve_it(self):
        self.engine()
        long, i = self.add(50 * BUDGET), 0
        while long.id not in self.ends:
            while len(self.e.waiting) < 4:
                self.add(700)
            self.e.step()
            i += 1
            self.assertLess(i, 1000)
        self.assertLess(self.now, 50 * 1.029 * 4 + 5)       # half of the time, and at least half of those steps

    def test_shorter_long_prompt_overtakes(self):
        self.engine()
        big, small = self.add(100 * BUDGET), self.add(10 * BUDGET)
        self.drain()
        self.assertLess(self.ends[small.id], 25)            # every other chunk until then
        self.assertLess(self.ends[big.id], 115)

    def test_equal_ones_in_order(self):
        self.engine()
        rs = [self.add(10 * BUDGET) for _ in range(3)]
        self.drain()
        ends = [self.ends[r.id] for r in rs]
        self.assertEqual(ends, sorted(ends))
        self.assertLess(ends[0], 12)

    def test_short_requests_do_not_take_its_blocks(self):
        self.engine(blocks=16 * 20)                          # 20 steps' worth
        self.add(19 * BUDGET)
        self.e.step()
        for _ in range(20):
            self.add(900)
        self.drain()
        self.assertEqual(self.preempted, 0)

    def test_long_prompt_without_room(self):
        """It waits for an older one while short requests pass; it is not kept waiting by those."""
        self.engine(blocks=16 * 20)
        first, second = self.add(15 * BUDGET), self.add(15 * BUDGET)
        self.e.step()
        shorts = [self.add(100) for _ in range(3)]
        n = 0
        while second.id not in self.ends:
            self.e.step()
            if len(self.e.waiting) < 3:
                self.add(3 * 64 + 1, 200)
            n += 1
            self.assertLess(n, 20000)
        self.assertTrue(all(self.ends[r.id] < self.ends[first.id] for r in shorts))
        self.assertLess(self.ends[second.id], 150)

    def test_random_mixes_finish(self):
        for seed in range(30):
            rng = random.Random(seed)
            self.engine(blocks=rng.choice((100, 200, 400)), slots=rng.choice((2, 8)))
            room, rs = self.e.config.num_kv_blocks * 64, []
            for _ in range(25):
                n = rng.randrange(1, rng.choice((300, 3000, room - 300)))
                rs.append(self.add(n, rng.randrange(1, 300)))
                for _ in range(rng.randrange(40)):
                    self.e.step()
            self.drain()
            self.assertTrue(all(len(r.output_ids) == r.params.max_tokens for r in rs))


if __name__ == "__main__":
    unittest.main()
