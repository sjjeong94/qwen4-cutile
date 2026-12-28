"""What requests share through the prefix cache: system prompts, documents, whole prompts; and which entries stay
(Engine + PrefixCache with a fake model). Host only."""

import random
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
    def engine(self, snapshots=8, slots=8, budget=4096, blocks=512):
        e = self.e = E.Engine.__new__(E.Engine)
        e.config = E.EngineConfig(model_dir="", max_num_seqs=slots, max_num_batched_tokens=budget, speculative=False,
                                  num_kv_blocks=blocks, eos_token_ids=())
        e.user_turn = (START, USER)
        e.stats = dict.fromkeys(("steps", "prompt_tokens", "generated_tokens", "prefix_cache_hits",
                                 "prefix_cache_hit_tokens"), 0)
        cache = SimpleNamespace(reset_slot=lambda s: None, load_host_state=lambda s, ids: None, copy_slot=lambda a, b: None,
                                conv={}, ssm={})
        e.cache, e.pool = cache, BlockPool(blocks)
        e.prefix = PrefixCache(SimpleNamespace(linear_layers=[]), cache, e.pool, snapshots, 64)
        e.free_slots, e.spare_slots, e.copies, e.waiting, e.running = deque(range(slots)), (), {}, deque(), []
        self.steps = []      # per step: {request id: (start, tokens, snapshot)}
        e.model_cls = SimpleNamespace(decode_tokens=16)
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

    def chunks(self, first=0):
        """[(position, tokens, snapshot at)] of the first request of each step."""
        return [(at, n, at + snap[1] if snap else None) for (at, n, snap), *_ in self.steps[first:]]

    def test_questions_about_a_document(self):
        """The second one starts from the last snapshot inside the document, the third where the first two parted."""
        self.engine()
        doc = [START, USER] + [10 + i % 977 for i in range(20_000)]
        a, b, c = (doc + [2000 + q] * 100 for q in range(3))
        first = self.add(a)
        self.drain()
        self.assertEqual(self.chunks(), [(4032 * i, 4032, 4032 * (i + 1)) for i in range(4)] + [(16128, 3974, 20096)])
        second = self.add(b)
        self.drain()
        self.assertEqual(self.chunks(5), [(16128, 3974, 19968)])        # one step: no entry for its end
        third = self.add(c)
        self.drain()
        self.assertEqual(self.chunks(6), [(19968, 134, 20096)])
        self.assertEqual([r.cached_tokens for r in (first, second, third)], [0, 16128, 19968])

    def test_snapshots_depend_on_the_prompt_alone(self):
        """Without what the cache holds (--no-answer-cache) all requests end their chunks at the same places, also next to
        others that decode: ends of chunks round the state."""
        for budget in (1024, 2048, 4096, 8192):
            for system in (0, 300, 5000):
                ids, want = prompt(system, 1, 21_000) if system else [START, USER] + [7] * 21_000, None
                for decoding in (0, 3, 15):
                    e = self.engine(budget=budget, slots=16, blocks=4096)
                    e.config.cache_answers, e.config.long_prompt_share = False, 1
                    others = [self.add([i] * 5, 10**6) for i in range(decoding)]
                    e.step()
                    self.steps.clear()
                    r = self.add(ids)
                    while not r.output_ids:
                        e.step()
                    mine = [q for s in self.steps for q in s if q[1] > 1]
                    self.assertEqual([at + n for at, n, _ in mine[:-1]], [at for at, _, _ in mine[1:]])
                    snaps = [at + snap[1] for at, _, snap in mine if snap]
                    want = want or (len(mine), snaps)
                    self.assertEqual((len(mine), snaps), want, (budget, system, decoding))
                    self.assertTrue(set(snaps[:-1]) <= {at + n for at, n, _ in mine})
                    # (the others have steps of their own)
                    decodes = [s for s in self.steps if s[0][1] == 1]
                    self.assertEqual(len(decodes), len(mine) if decoding else 0)
                    self.assertEqual(sum(o.num_tokens for o in others), decoding * (6 + len(decodes)))
                self.assertLessEqual(want[0], -(-len(ids) // budget) + 1 + (system > 0))        # at most one step more

    def test_same_prompt_at_once(self):
        """n > 1: one request computes it, the others wait for its entry."""
        self.engine()
        rs = [self.add([START, USER] + [7] * 798) for _ in range(4)]
        self.drain()
        self.assertEqual([r.cached_tokens for r in rs], [0] + [768] * 3)
        self.assertEqual(sum(n for s in self.steps for _, n, _ in s), 800 + 3 * 32)
        rs = [self.add([START, USER] + [8] * 98) for _ in range(4)]     # too short to wait for
        self.e.step()
        self.assertEqual(len(self.steps[-1]), 4)
        self.drain()

    def test_same_document_at_once(self):
        self.engine()
        doc = [START, USER] + [10 + i % 977 for i in range(12_000)]
        a, b = self.add(doc + [2000] * 100), self.add(doc + [2001] * 100)
        self.drain()
        self.assertEqual((a.cached_tokens, b.cached_tokens), (0, 8064))

    def test_a_cached_long_prompt_is_not_a_long_one(self):
        """It starts at once, not in turns with a long prompt that is being computed."""
        e = self.engine()
        doc = [7] * 9000
        self.add(doc)
        self.drain()
        self.add([8] * 20_000)
        e.step()
        r = self.add(doc + [9] * 50)
        e.step()
        self.assertEqual(r.status, E.Status.FINISHED)

    # ---- which entries stay
    def ask(self, ids, max_tokens=1):
        r = self.add(ids, max_tokens)
        self.drain()
        return r.cached_tokens

    def test_document_outlives_short_questions(self):
        self.engine(snapshots=6)
        doc = [START, USER] + [7] * 15_000
        self.ask(doc + [8] * 100)
        for q in range(40):
            self.ask([START, USER] + [100 + q] * 200)
        self.assertEqual(self.ask(doc + [9] * 100), 12_096)

    def test_but_not_for_ever(self):
        self.engine(snapshots=6)
        doc = [START, USER] + [7] * 5_000
        self.ask(doc + [8] * 100)
        for q in range(200):
            self.ask([START, USER] + [100 + q] * 200)
        self.assertEqual(self.ask(doc + [9] * 100), 0)

    def test_long_chats_in_turns(self):
        """8 of them fit into 12 rows, though each turn makes an entry and the first one another inside the prompt."""
        self.engine(snapshots=12, blocks=2048)
        chats = [[START, USER] + [100 + i] * 6000 for i in range(8)]
        for turn in range(4):
            for i, ids in enumerate(chats):
                cached = self.ask(ids)
                if turn:        # (the first round makes 16 entries: some of the chats keep the one inside only)
                    self.assertGreaterEqual(cached, len(ids) - 300 if turn > 1 else 4032)
                chats[i] = ids + [START, USER] + [50 + turn] * 100

    def test_as_many_chats_as_rows(self):
        """Each one's last entry stays: that every turn replaces two of its own does not age those of the others."""
        self.engine(snapshots=16, slots=16, blocks=2048)
        chats = [[START, USER] + [100 + i] * 100 for i in range(16)]
        for turn in range(5):
            for i, ids in enumerate(chats):
                r = self.add(ids, 150)
                self.drain(200)
                if turn:
                    self.assertGreater(r.cached_tokens, len(ids) - 200, (turn, i))
                chats[i] = ids + r.output_ids + [START, USER] + [50 + turn] * 90

    def test_blocks_come_from_the_end_of_an_old_prompt(self):
        """The rest of it can be used again, and the snapshots inside it are not dropped for nothing."""
        e = self.engine()               # 512 blocks: 32,768 tokens
        a, b = [START, USER] + [7] * 20_000, [START, USER] + [8] * 18_000
        self.ask(a)
        self.ask(b)
        self.assertEqual(self.ask(a + [9] * 100), 12_096)
        self.assertEqual(sum(e.pool.ref), sum(len(x.blocks) for x in e.prefix.entries.values()))

    def test_cache_stays_if_it_would_not_make_enough_room(self):
        e = self.engine()
        doc = [START, USER] + [7] * 9_000
        self.ask(doc)
        running = self.add([5] * 15_000, 2000)
        for _ in range(10):
            e.step()
        waiting = self.add([6] * 20_000)
        for _ in range(10):
            e.step()
        self.assertEqual((running.status, waiting.status), (E.Status.RUNNING, E.Status.WAITING))
        self.assertGreater(len(e.prefix.entries), 2)
        for r in (running, waiting):
            e._finish(r, "abort")
        self.assertEqual(self.ask(doc + [9] * 100), 8_960)

    def test_boundary_at_the_last_block(self):
        """System prompt and prompt end in the same block, or one token is left after it: one entry."""
        self.engine()
        for n_user in (3, 62, 63):
            self.add(prompt(960, n_user, n_user))
            self.drain()
        self.assertTrue(all(s[0][1] > 0 for s in self.steps))


if __name__ == "__main__":
    unittest.main()
