"""KV of the prefix cache in host memory (HostBlocks): what a request finds in its blocks is what was computed for its tokens,
wherever they have been in the meantime, and preempted requests go on from their last state. Engine + PrefixCache with a
fake model that remembers what each block holds. Host only."""

import queue
import random
import threading
import time
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest import mock

from qwen4_cutile.engine import engine as E
from qwen4_cutile.engine import prefix_cache as P
from qwen4_cutile.engine.request import Request, SamplingParams
from tests.test_drafts import FakeEngineTest


class FakeHost(P.HostBlocks):
    """Copies the fake model's blocks."""

    def __init__(self, model, blocks):
        super().__init__([(0, 1 << 20, 1 << 20)], blocks << 20)
        self.model, self.kv, self.copied, self.taken = model, {}, Counter(), 0
        self.per_piece = 8

    def _take(self, n):
        self.taken += n >> 20

    def copy(self, pairs, out):
        for b, h in pairs:
            if out:
                self.kv[h] = list(self.model.kv[b])
            else:
                self.model.kv[b] = list(self.kv[h])
            self.copied[out] += 1


class HostBlocksTest(FakeEngineTest):
    def start(self, rows=8, blocks=40, host=100, **kw):
        m = self.engine(rows=rows, blocks=blocks, **kw)
        m.kv = {b: [None] * 64 for b in range(blocks)}
        step = m.step

        def checked(batch, *a, **k):
            """The blocks of a sequence hold its earlier tokens (seen in every prefill, and now and then); the step adds its
            own."""
            for s in batch:
                if len(s.tokens) > 1 and not s.decode or self.rng.random() < 0.1:
                    state = m.state[s.slot]
                    held = [t for b in s.block_table for t in m.kv[b]]
                    self.assertEqual(held[: len(state)], state)
            for s in batch:
                for p, t in enumerate(s.tokens, s.start_pos):
                    m.kv[s.block_table[p // 64]][p % 64] = t
            return step(batch, *a, **k)
        m.step = checked
        e = self.e
        self.preempted = 0
        preempt = e._preempt

        def count(r):
            self.preempted += 1
            preempt(r)
        e._preempt = count
        if host:
            e.prefix.host = FakeHost(m, host)
        for p in (mock.patch.object(P.dev, "available_ram", return_value=1 << 40), mock.patch.object(P.log, "warning"),
                  mock.patch.object(E.log, "warning")):
            p.start()
            self.addCleanup(p.stop)
        return e

    def check_refs(self):
        prefix, host = self.e.prefix, self.e.prefix.host
        entries = list(prefix.entries.values())
        self.assertEqual(sorted(e.snap for e in entries) + sorted(prefix.free_snaps),
                         sorted(e.snap for e in entries) + sorted(set(range(self.rows)) - {e.snap for e in entries}))
        held = Counter(b for e in entries for b in e.blocks)
        self.assertEqual(self.e.pool.ref, [held[b] for b in range(len(self.e.pool.ref))])
        if host is not None:
            use = Counter(b for e in entries for b in e.host)
            self.assertEqual(host.ref, [use[b] for b in range(len(host.ref))])
            self.assertEqual({b: k for k, b in host.at.items()}, {b: host.key[b] for b in use})
            self.assertEqual(sorted([*host.free, *use]), list(range(len(host.ref))))
            self.assertLessEqual(len(host.ref), host.most)
        for e in entries:
            self.assertIn(len(e.blocks), (0, e.pos // 64))
            self.assertTrue(e.blocks or len(e.host) == e.pos // 64)

    def turn(self, ids, answer, more=20):
        r = self.request(ids + [self.rng.randrange(1000) for _ in range(more)], answer)
        self.run_all([r])
        return r

    def test_two_chats_in_turns(self):
        """Together they are longer than the GPU's blocks. Only what is new is copied, and nothing computed again."""
        self.rows = 8
        e = self.start(rows=8, blocks=40, host=100)
        chats = [[], []]
        for turn in range(6):
            for i, ids in enumerate(chats):
                r = self.turn(ids, 60, more=1400 if not turn else 40)
                self.assertGreaterEqual(r.cached_tokens, len(ids) - 124 if turn else 0)     # (a block and the answer)
                chats[i] = r.all_ids
                self.check_refs()
        whole = sum(len(ids) // 64 for ids in chats)
        self.assertGreater(whole, 40)
        self.assertLessEqual(e.prefix.host.copied[True], whole)
        self.assertEqual(self.preempted, 0)
        e = self.start(rows=8, blocks=40, host=0)
        chats = [self.turn([], 60, more=1400).all_ids for _ in range(2)]
        self.assertLess(self.turn(chats[0], 60).cached_tokens, 1200)

    def test_preempted_request_goes_on(self):
        """Two answers get too long for the GPU: the younger one stops, and later computes less than a block again."""
        for host, most in ((100, 2 * 64), (0, 10**6)):
            self.rows = 8
            e = self.start(rows=8, blocks=40, host=host, drafts=(0, 3))
            a, b = [self.request([self.rng.randrange(1000) for _ in range(600)], 1200) for _ in range(2)]
            self.run_all([a, b])
            self.check_refs()
            self.assertGreater(self.preempted, 0)
            again = e.stats["prompt_tokens"] - 1200
            self.assertLessEqual(max(a.cached_tokens, b.cached_tokens), 600)
            if host:
                self.assertGreater(e.prefix.host.copied[False], 0)
                self.assertLess(sum(s[-1] for s in self.e.model.steps if max(s) > 20), 1200 + self.preempted * most)

    def test_less_host_memory_than_an_entry(self):
        self.rows = 4
        e = self.start(rows=4, blocks=40, host=10)
        long = self.turn([], 5, more=1500).all_ids
        self.turn([], 5, more=1500)
        self.assertEqual(e.prefix.host.copied[True], 0)
        self.assertLess(self.turn(long, 5).cached_tokens, 1500)
        self.check_refs()

    def test_memory_is_taken_as_needed(self):
        self.rows = 8
        e = self.start(rows=8, blocks=40, host=100)
        self.turn([], 5, more=1500)
        self.assertEqual(e.prefix.host.taken, 0)
        self.turn([], 5, more=1500)
        self.assertEqual(e.prefix.host.taken, 24)           # 23 blocks, in pieces of 8
        with mock.patch.object(P.dev, "available_ram", return_value=P.HostBlocks.LEAVE):
            ids = self.turn([], 5, more=1500).all_ids
            self.turn([], 5, more=1500)
            self.assertEqual((e.prefix.host.taken, e.prefix.host.most), (24, 24))
        self.assertGreater(self.turn(ids, 5).cached_tokens, 1400)       # the others were dropped for it
        self.check_refs()

    def test_idle_blocks_move_a_few_at_a_time(self):
        self.rows = 8
        with mock.patch.multiple(E.Engine, IDLE_BLOCKS=10, MOVE_BLOCKS=4):
            e = self.start(rows=8, blocks=100, host=100)
            old = self.turn([], 5, more=1500).all_ids       # 23 blocks
            self.assertEqual(e.prefix.host.copied[True], 0)
            e._move_idle_blocks()
            self.assertEqual(e.prefix.host.copied[True], 4)
            self.check_refs()
            while e._move_idle_blocks():
                self.check_refs()
            self.assertEqual((e.prefix.host.copied[True], len(e.pool)), (23, 100))
            self.assertGreater(self.turn(old, 5).cached_tokens, 1400)

    def test_failed_step(self):
        """What it had reserved for its snapshot is free again: the row, and the hold on earlier copies in host memory."""
        self.rows = 3
        e = self.start(rows=3, blocks=40, host=100)
        ids = self.turn([], 5, more=1500).all_ids
        self.turn([], 5, more=1500)         # the first one's KV goes to host memory
        step, e.model.step = e.model.step, mock.Mock(side_effect=MemoryError)
        for _ in range(4):
            r = Request(ids + [1] * 200, SamplingParams(max_tokens=5), lambda out: None)
            e.waiting.append(r)
            with self.assertRaises(MemoryError):
                e._step()
            self.assertGreater(r.cached_tokens, 1400)
            e._finish(r, "error", error="failed")
            self.check_refs()
        e.model.step = step
        self.assertGreater(self.turn(ids, 5).cached_tokens, 1400)
        self.check_refs()

    def test_random(self):
        """Chats, documents and equal prompts, some at the same time, with little room everywhere."""
        moved = Counter()
        for seed in range(12):
            rng = random.Random(seed)
            self.rows = rng.choice((3, 6, 16))
            blocks, host = rng.randrange(30, 45), rng.choice((0, 15, 40, 200))
            with mock.patch.multiple(E.Engine, IDLE_BLOCKS=rng.choice((5, 20, 60)), MOVE_BLOCKS=rng.choice((1, 7, 50))):
                e = self.start(rows=self.rows, blocks=blocks, host=host, drafts=(0, rng.choice((0, 3))))
                texts = [[rng.randrange(1000) for _ in range(rng.randrange(50, 1100))] for _ in range(5)]
                for _ in range(25):
                    reqs = []
                    for _ in range(rng.choice((1, 1, 2, 7))):
                        ids = rng.choice(texts)
                        ids = ids[: rng.choice((len(ids), rng.randrange(1, len(ids) + 1)))]
                        reqs.append(self.request(ids + [rng.randrange(1000) for _ in range(rng.choice((0, 5, 90)))],
                                                 rng.choice((1, 30, 150, 500))))
                    self.run_all(reqs, sorted(rng.randrange(12) for _ in reqs))
                    self.check_refs()
                    r = rng.choice(reqs)
                    if len(r.all_ids) < 1100:
                        texts[rng.randrange(5)] = r.all_ids
                if host:
                    moved += e.prefix.host.copied
                moved["preempted"] += self.preempted
        self.assertGreater(min(moved[True], moved[False], moved["preempted"]), 10, moved)


class IdleTest(unittest.TestCase):
    """What the engine's thread does while there are no requests."""

    def run_engine(self, idle, calls=False):
        """An engine that takes one step per request. idle: what _idle returns or raises, one after the other (then False).
        calls: it gets calls, and no requests."""
        e = E.Engine.__new__(E.Engine)
        e._inbox, e._wake, e._ready, e._stop, e._init_error = queue.Queue(), threading.Event(), threading.Event(), False, None
        e.running, e.waiting, self.calls = [], [], []
        e._init_gpu = lambda: None
        if not calls:
            e._drain_inbox = lambda: [e.waiting.append(e._inbox.get()[1]) for _ in range(e._inbox.qsize())]
        e.step = lambda: self.calls.append(("step", e.waiting.pop()))
        idle = iter(idle)

        def work():
            got = next(idle, False)
            self.calls.append(got)
            if isinstance(got, Exception):
                raise got
            return got
        e._idle = work
        e.start()
        self.addCleanup(e.shutdown)
        return e

    def until(self, n):
        end = time.monotonic() + 5
        while len(self.calls) < n and time.monotonic() < end:
            time.sleep(0.001)
        time.sleep(0.02)

    REQUEST = SimpleNamespace(images=[])

    def test_until_nothing_is_left(self):
        e = self.run_engine([True, True, False, True, False])
        self.until(3)
        self.assertEqual(self.calls, [True, True, False])
        e.add_request(self.REQUEST)
        self.until(6)
        self.assertEqual(self.calls[3:], [("step", self.REQUEST), True, False])
        time.sleep(0.6)
        self.assertEqual(len(self.calls), 6)            # (it does not try again and again)

    def test_calls_from_another_thread(self):
        e = self.run_engine([], calls=True)
        self.assertEqual(e.call(lambda: threading.current_thread().name), "qwen4-engine")
        with self.assertRaises(ZeroDivisionError):
            e.call(lambda: 1 / 0)
        self.assertEqual(e.call(lambda: 5), 5)

    def test_a_failure_is_not_repeated(self):
        failed = MemoryError("no")
        with mock.patch.object(E.log, "exception") as logged:
            e = self.run_engine([True, failed, True])
            self.until(2)
            self.assertEqual(self.calls, [True, failed])
            self.assertEqual(logged.call_count, 1)
            e.add_request(self.REQUEST)
            self.until(5)
            self.assertEqual(self.calls[2:], [("step", self.REQUEST), True, False])


if __name__ == "__main__":
    unittest.main()
