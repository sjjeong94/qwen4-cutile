"""Scheduling of shared system prompts (Engine + PrefixCache with a fake model). Host only."""

import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

from qwen4_cutile.engine import engine as E
from qwen4_cutile.engine.prefix_cache import BlockPool, PrefixCache
from qwen4_cutile.engine.request import Request, SamplingParams

START, USER = 1, 2


def prompt(system: int, user, n_user=100):
    """A system turn of `system` tokens, then a user turn whose tokens depend on `user`."""
    return [START, 3] + [10 + i % 50 for i in range(system - 2)] + [START, USER] + [1000 + user] * n_user


class SharedPrefixTest(unittest.TestCase):
    def engine(self, snapshots=8, slots=8, budget=4096):
        e = self.e = E.Engine.__new__(E.Engine)
        e.config = E.EngineConfig(model_dir="", max_num_seqs=slots, max_num_batched_tokens=budget, speculative=False,
                                  num_kv_blocks=512, eos_token_ids=())
        e.user_turn = (START, USER)
        e.stats = dict.fromkeys(("steps", "prompt_tokens", "generated_tokens", "prefix_cache_hits",
                                 "prefix_cache_hit_tokens"), 0)
        cache = SimpleNamespace(reset_slot=lambda s: None, load_host_state=lambda s, ids: None)
        e.cache, e.pool = cache, BlockPool(512)
        e.prefix = PrefixCache(SimpleNamespace(linear_layers=[]), cache, e.pool, snapshots, 64)
        e.free_slots, e.spare_slots, e.copies, e.waiting, e.running = deque(range(slots)), (), {}, deque(), []
        self.steps = []      # per step: {request id: (start, tokens, snapshot)}
        e.model = SimpleNamespace(step=lambda seqs, *a, **k: self.steps.append(
            [(s.start_pos, len(s.tokens), s.snapshot) for s in seqs]) or SimpleNamespace(logits=None))
        e._sample = lambda logits, rows: ([5] * len(rows), [None] * len(rows))
        p = mock.patch.object(E, "ForwardBatch", lambda seqs, bs: seqs)
        p.start()
        self.addCleanup(p.stop)
        return e

    def add(self, ids, max_tokens=1):
        r = Request(ids, SamplingParams(max_tokens=max_tokens), lambda out: self.assertIsNone(out.error))
        r.detok = SimpleNamespace(add=lambda ids: "", flush=lambda: "", stopped=False)
        self.e._find_shared_prefix(r)
        self.e.waiting.append(r)
        return r

    def drain(self, limit=100):
        while self.e.waiting or self.e.running:
            self.e.step()
            limit -= 1
            self.assertGreater(limit, 0, "engine does not finish")

    def test_second_conversation_reuses_the_system_prompt(self):
        self.engine()
        self.add(prompt(1000, 1))
        self.drain()
        # 1000 -> 960 whole blocks; then the rest, with the usual snapshot near its end (1088)
        self.assertEqual([s[0][:2] for s in self.steps], [(0, 960), (960, 142)])
        self.assertEqual([s[0][2][1] for s in self.steps], [960, 128])
        b = self.add(prompt(1000, 2))
        self.drain()
        self.assertEqual(b.cached_tokens, 960)
        self.assertEqual([s[0][:2] for s in self.steps[2:]], [(960, 142)])   # same chunk as the first request's

    def test_simultaneous_requests_compute_it_once(self):
        self.engine()
        rs = [self.add(prompt(1000, u)) for u in range(5)]
        other = self.add(prompt(500, 9)[::-1])       # unrelated: not held back
        self.drain()
        self.assertEqual([r.cached_tokens for r in rs], [0] + [960] * 4)
        self.assertEqual(len(self.steps[0]), 2)
        self.assertEqual(other.cached_tokens, 0)

    def test_long_system_prompt_over_several_chunks(self):
        self.engine(budget=512)
        a, b = self.add(prompt(2000, 1)), self.add(prompt(2000, 2))
        self.drain()
        self.assertEqual((a.cached_tokens, b.cached_tokens), (0, 1984))

    def test_waiters_survive_abort_and_preemption(self):
        for stop in ("abort", "preempt"):
            e = self.engine(budget=512)
            a, b = self.add(prompt(2000, 1)), self.add(prompt(2000, 2))
            e.step()
            self.assertEqual((e.running, list(e.waiting)), ([a], [b]))
            e._finish(a, "abort") if stop == "abort" else e._preempt(a)
            self.drain()
            self.assertEqual(b.output_ids, [5])
            self.assertEqual(sum(e.pool.ref), sum(len(x.blocks) for x in e.prefix.entries.values()))

    def test_system_prompt_outlives_many_turns(self):
        self.engine(snapshots=3)
        ids = prompt(1000, 1)
        for turn in range(6):                        # every turn adds an entry
            self.add(list(ids))
            self.drain()
            ids += [START, USER] + [2000 + turn] * 100
        new = self.add(prompt(1000, 7))
        self.drain()
        self.assertEqual(new.cached_tokens, 960)

    def test_system_prompt_in_use_outlives_older_entries(self):
        self.engine(snapshots=3)
        for ids in (prompt(1000, 1), prompt(1000, 2), [7] * 200, prompt(1000, 3)):     # the third drops the first's
            r = self.add(ids)
            self.drain()
        self.assertEqual(r.cached_tokens, 960)

    def test_not_used_for_short_or_missing_system_prompts(self):
        self.engine()
        for ids in (prompt(200, 1), [START, USER] + [7] * 900, [7] * 900):
            r = self.add(ids)
            self.assertEqual(r.shared_pos, 0)
        self.drain()
        self.assertEqual(len(self.steps[0]), 3)

    def test_boundary_at_the_last_block(self):
        """System prompt and prompt end in the same block, or one token is left after it: one entry."""
        self.engine()
        for n_user in (3, 62, 63):
            self.add(prompt(960, n_user, n_user))
            self.drain()
        self.assertTrue(all(s[0][1] > 0 for s in self.steps))


if __name__ == "__main__":
    unittest.main()
