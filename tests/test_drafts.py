"""Verify steps and state copies of the engine, with a model whose state is the tokens a slot was fed: neither drafts nor
the prefix cache may change an output. Host only."""

import random
import unittest
from collections import deque
from types import SimpleNamespace
from unittest import mock

from qwen4_cutile.engine import engine as E
from qwen4_cutile.engine.prefix_cache import BlockPool, PrefixCache
from qwen4_cutile.engine.request import Request, SamplingParams
from qwen4_cutile.model.qwen4 import Qwen4Model


def next_token(tokens) -> int:
    return hash(tuple(tokens)) % 1000


class FakeModel:
    """40 layers, 1 ms each for a decode step, and 25 ms for a step that computes prompts."""
    decode_tokens = 16

    def __init__(self):
        self.state, self.rows, self.verified, self.steps = {}, {}, {}, []      # rows: the prefix cache's
        self.now, self.prompts = 0.0, []        # prompts: slots of the prefill step under way
        self.between = 0                        # steps between the layers of another one

    def step(self, seqs, cache, snapshots=None, between=None):
        verify = [s for s in seqs if len(s.tokens) > 1 and s.decode]
        spares = [s.spare for s in verify]
        assert len({*self.prompts, *spares, *(s.slot for s in seqs)}) == len(self.prompts) + len(spares) + len(seqs), \
            "a spare slot is in use"
        assert all(s.snapshot is None or s.decode is False or s.decode is None and len(s.tokens) > 1 for s in seqs)
        prefill = sum(len(s.tokens) for s in seqs) > self.decode_tokens
        assert not prefill or not self.prompts
        self.between += bool(self.prompts)
        self.verified, logits = {s.slot: (s.spare, s.tokens) for s in verify}, []
        self.steps.append([len(s.tokens) for s in seqs])
        for s in seqs:
            state = self.state[s.slot]
            assert len(state) == s.start_pos, "the state is not that of the request's cached tokens"
            if s in verify:
                self.state[s.spare] = state
            self.state[s.slot] = state + s.tokens
            if s.snapshot is not None and s.snapshot[0] >= 0:
                self.rows[s.snapshot[0]] = state + s.tokens[: s.snapshot[1]]
            n = len(s.tokens)
            logits += [next_token(state + s.tokens[: j + 1]) for j in range(n - s.logit_rows, n)]
        if prefill:
            self.prompts = [s.slot for s in seqs]
            for _ in range(39):
                self.now += 0.025
                if between is not None:
                    between()
            self.prompts = []
        self.now += 0.025 if prefill else 0.040
        return SimpleNamespace(logits=logits)

    def rollback(self, cache, res, kept):
        new = {}
        for slot, k, dst in kept:
            spare, tokens = self.verified[slot]
            assert 0 < k < len(tokens) and dst not in [s for s, _ in self.verified.values()] and dst not in new
            new[dst] = self.state[spare] + tokens[:k]
        self.state.update(new)


class FakeEngineTest(unittest.TestCase):
    def engine(self, seqs=16, spare=0, rows=0, wrong=0.2, drafts=(0, 19), blocks=4096):
        """rows: of the prefix cache. drafts: per request and step, at least and at most, a share `wrong` of them wrong."""
        self.rng, m = random.Random(1), FakeModel()
        e = self.e = E.Engine.__new__(E.Engine)
        e.config = E.EngineConfig(model_dir="", max_num_seqs=seqs, num_kv_blocks=blocks, eos_token_ids=(), spec_max_batch=8)
        e.stats = dict.fromkeys(("steps", "prompt_tokens", "generated_tokens", "spec_steps", "spec_drafted",
                                 "spec_accepted", "spec_accepted_first"), 0)
        e.model, e.model_cls, e.pool, e.prefix = m, FakeModel, BlockPool(blocks), None
        e.cache = SimpleNamespace(reset_slot=lambda s: m.state.__setitem__(s, []),
                                  copy_slot=lambda a, b: m.state.__setitem__(b, m.state[a]))
        if rows:
            p = e.prefix = PrefixCache(SimpleNamespace(linear_layers=[]), e.cache, e.pool, rows, 64)
            p.save = lambda slot, row: m.rows.__setitem__(row, m.state[slot])
            p.load = lambda entry, slot, ids: m.state.__setitem__(slot, m.rows[entry.snap])
        e.free_slots, e.spare_slots, e.copies = deque(range(seqs)), range(seqs, seqs + spare), {}
        e.waiting, e.running = deque(), []
        e._sample = lambda logits, rows: (logits, [None] * len(rows))
        alloc = e.pool.alloc

        def outside(n, long=False):
            assert not n or not m.prompts, "blocks taken in the middle of a prefill step"
            return alloc(n, long)
        e.pool.alloc = outside

        def draft(plan, res, starts):
            for r in e.running:
                if r.slot in m.prompts:
                    continue
                r.drafts, ids = [], r.all_ids
                for _ in range(self.rng.randint(*drafts)):
                    r.drafts.append(next_token(ids) if self.rng.random() > wrong else -1)
                    ids.append(r.drafts[-1])
        e._draft = draft
        for name, new in (("ForwardBatch", lambda seqs, bs: seqs), ("time", SimpleNamespace(monotonic=lambda: m.now))):
            p = mock.patch.object(E, name, new)
            p.start()
            self.addCleanup(p.stop)
        return m

    def request(self, prompt, max_tokens):
        r = Request(list(prompt), SamplingParams(max_tokens=max_tokens), lambda out: self.assertIsNone(out.error))
        r.detok = SimpleNamespace(add=lambda ids: "", flush=lambda: "", stopped=False)
        return r

    def random_requests(self, n, tokens=(1, 80)):
        return [self.request([self.rng.randrange(1000) for _ in range(self.rng.randrange(1, 40))], self.rng.randint(*tokens))
                for _ in range(n)]

    def run_all(self, reqs, arrivals=None):
        """Run them to the end; arrivals: the step at which each comes (default: the first)."""
        e, step, todo = self.e, 0, list(zip(arrivals or [0] * len(reqs), reqs))
        while e.waiting or e.running or todo:
            while todo and todo[0][0] <= step:
                e.waiting.append(todo.pop(0)[1])
            e._step()
            step += 1
        for r in reqs:
            ids = list(r.prompt_ids)
            for _ in range(r.params.max_tokens):
                ids.append(next_token(ids))
            self.assertEqual(r.all_ids, ids)
        self.assertEqual(sorted(e.free_slots), list(range(e.config.max_num_seqs)))
        self.assertEqual(e.copies, {})
        self.assertEqual(sum(e.pool.ref), sum(len(x.blocks) for x in e.prefix.entries.values()) if e.prefix else 0)


class DraftsTest(FakeEngineTest):
    def test_drafts_do_not_change_the_output(self):
        for rows in (0, 4):
            for n in (1, 2, 5, 8, 40):
                self.engine(rows=rows)
                self.run_all(self.random_requests(n, (1, 200)), sorted(self.rng.randrange(1 + 3 * n) for _ in range(n)))
                self.assertGreater(self.e.stats["spec_accepted"], 5 * n)

    def test_decode_steps_between_the_layers_of_a_prefill_step(self):
        """Requests that decode go on while the prompts of others are computed, and end in the middle of that."""
        between = 0
        for n in (2, 5, 12):
            m = self.engine(rows=4, drafts=(0, 5))
            reqs = self.random_requests(n, (1, 200))
            for r in reqs[::2]:
                r.prompt_ids += [self.rng.randrange(1000) for _ in range(self.rng.randrange(9000))]
            self.run_all(reqs, sorted(self.rng.randrange(1 + 3 * n) for _ in range(n)))
            self.assertEqual((self.e._prompts, self.e._between), ([], False))
            between += m.between
        self.assertGreater(between, 15)

    def test_a_snapshot_after_one_token(self):
        """Another prompt leaves so little of a step that it ends one token before the next snapshot point."""
        m = self.engine(rows=4, drafts=(0, 0))
        self.run_all([self.request([1] * 65, 5), self.request([2] * 4500, 5)])
        self.assertEqual(m.steps[:2], [[65, 4031], [1, 1]])
        self.assertEqual(sorted(x.pos for x in self.e.prefix.entries.values()), [64, 4032, 4480])

    def test_they_fit_into_a_decode_step(self):
        for n in range(1, 9):
            m = self.engine(wrong=0, drafts=(19, 19))
            self.run_all([self.request([j] * 20, 65) for j in range(n)])
            most, rest = 16 // n, 64 % (16 // n)
            self.assertEqual(m.steps[1:], [[most] * n] * (64 // most) + [[rest] * n] * (rest > 0))

    def test_new_requests_may_take_the_last_free_slot(self):
        # 4 requests verify drafts with the 4 slots that are free, until 4 more requests come
        m = self.engine(8, drafts=(3, 3))
        self.run_all([self.request([j] * 20, 80) for j in range(8)], [0] * 4 + [6] * 4)
        self.assertEqual(m.steps[1:7], [[4] * 4] * 5 + [[1] * 4])
        self.assertEqual(len(m.steps[7]), 4)        # the prompts

    def test_drafts_take_no_blocks_from_other_requests(self):
        """The first request needs a third block 5 steps after the second one's end, but with drafts 3 steps before."""
        self.engine(blocks=3, wrong=1, drafts=(7, 7))
        self.e._preempt = lambda r: self.fail("preempted")
        self.run_all([self.request([1] * 60, 100), self.request([2], 64)])

    def own_drafts(self, right, probability):
        """An engine with its own _draft. right: how often the MTP is, probability: what it gives each draft."""
        class Batch(list):
            padded_tokens = 16
        m = self.engine()
        e = self.e
        del e._draft
        e.draft_head, m.experts = None, SimpleNamespace(maintain=lambda: None)

        def mtp_step(batch, cache, hidden, rows, head):
            running = {r.slot: r for r in e.running}
            ids = [running[s.slot].all_ids + running[s.slot].drafts for s in batch if s.logit_rows]
            return SimpleNamespace(logits=[next_token(x) if self.rng.random() < right else 1 for x in ids], hidden=None)
        m.mtp_step, m.read_ahead = mtp_step, lambda cache, items: self.assertTrue(all(t for _, t in items))
        e._greedy_p = lambda logits, n, ids: [(t, probability) for t in logits[:n]]
        step = m.step
        m.step = lambda *a, **k: SimpleNamespace(**vars(step(*a, **k)), hidden=None)
        for name, new in (("ForwardBatch", lambda seqs, bs: Batch(seqs)), ("_padded", mock.Mock())):
            p = mock.patch.object(E, name, new)
            p.start()
            self.addCleanup(p.stop)
        return m

    def test_prompt_with_one_token_left(self):
        """A prompt of a full step and one token has nothing after its first step that a draft could follow: this failed, and
        ended all other requests as well."""
        self.own_drafts(right=0.8, probability=0.9)
        self.e.config.max_num_batched_tokens = 32
        for n in (1, 2, 31, 32, 33, 34, 63, 64, 65, 66, 97, 129):
            self.run_all([self.request([7] * n, 20)])
            self.run_all([self.request([7] * k, 40) for k in (5, n, 3)], [0, 3, 3])
        self.assertGreater(self.e.stats["spec_accepted"], 200)

    def test_only_sure_drafts_with_a_small_expert_cache(self):
        """With more requests than Qwen4Model.draft_requests each gets one draft at most, from a probability of SURE_P on."""
        for n, probability, drafts in ((1, 0.8, 2), (2, 0.8, 2), (3, 0.89, 0), (3, 0.99, 1), (6, 0.89, 0), (6, 0.99, 1)):
            m = self.own_drafts(right=1, probability=probability)
            m.draft_requests = 2
            self.run_all([self.request([j] * 20, 61) for j in range(n)])
            self.assertEqual(m.steps[1], [1 + drafts] * n, (n, probability))
        model = SimpleNamespace(DRAFT_SLOTS=Qwen4Model.DRAFT_SLOTS, experts=SimpleNamespace(with_states=0))
        for model.experts.num_slots, n in ((1570, 1), (2851, 1), (4500, 2), (5800, 4), (6902, 8), (7600, 8)):
            self.assertEqual(Qwen4Model.draft_requests.fget(model), n)
        model.experts.num_slots, model.experts.with_states = 6700, 320
        self.assertEqual(Qwen4Model.draft_requests.fget(model), 4)

    def test_draft_model(self):
        """The DFlash2 model gets the context of every token once and in order, as many requests at a time as it has slots for,
        and as many drafts as fit into a step are verified."""
        for n, most in ((1, 7), (2, 4), (3, 2), (8, 1), (12, 0)):
            m = self.engine(rows=4)
            e, slots, asked = self.e, {}, []
            del e._draft
            e.config.draft, e._contexts, e.draft_head = "dflash2", {}, None
            m.w, m.experts = SimpleNamespace(lm_head="head"), SimpleNamespace(maintain=lambda: None)
            m.read_ahead = lambda cache, items: None

            def store(context, rows, positions, at):
                for row, pos, s in zip(rows, positions, at, strict=True):
                    r = next(r for r in e.running if e._contexts.get(r.id, [None])[0] == s)
                    self.assertEqual(context[row], (r.slot, pos))
                    if slots.get(s, (None, 0))[0] != r.id:
                        slots[s] = r.id, pos
                    self.assertEqual(slots[s][1], pos)
                    slots[s] = r.id, pos + 1

            def start(requests, k, head, ids):
                asked.append((len(requests), k))
                self.assertLessEqual(len(requests) * (1 + k), 16)
                out = []
                for s, first, pos, last in requests:
                    r = next(r for r in e.running if r.id == slots[s][0])
                    self.assertEqual((slots[s][1], r.output_ids[-1]), (pos, last))
                    toks = r.all_ids
                    for _ in range(k):
                        toks = toks + [next_token(toks) if self.rng.random() < 0.8 else 1]
                    out.append((toks[len(r.all_ids):], [0.9] * k))
                return out
            m.draft = SimpleNamespace(CONTEXTS=8, window=2048, most=7, store=store, start=start, finish=lambda x: x)
            step = m.step
            m.step = lambda seqs, *a, **k: SimpleNamespace(**vars(step(seqs, *a, **k)), context=[
                (s.slot, s.start_pos + j) for s in seqs for j in range(len(s.tokens))])
            self.run_all(self.random_requests(n, (100, 200)) + [self.request([5] * 3000, 100)] * (n == 1), None)
            self.assertEqual(e._contexts, {})
            self.assertGreater(e.stats["spec_accepted"], 50)
            self.assertEqual((n, most) in asked, most > 0)

    def test_idle_state_slots_hold_experts(self):
        """Nobody uses a state slot while it is lent, and no request has fewer than it can use because of that."""
        for seqs, extra in ((16, 0), (4, 4), (1, 2)):
            m = self.engine(seqs, spare=extra, rows=4)
            e, total, held, most = self.e, seqs + extra, set(), []
            e.spare_slots, e._states, e._lent_states = list(e.spare_slots), (total, 20), []

            def lend(states):
                self.assertFalse(held & set(states) or m.prompts)
                self.assertFalse(set(states) & ({r.slot for r in e.running} | set(e.copies)))
                held.update(states)
                for s in states:
                    m.state[s] = None                   # (an expert)

            def reclaim(states):
                self.assertLessEqual(set(states), held)
                self.assertFalse(m.prompts)
                held.difference_update(states)
            m.experts = SimpleNamespace(lend_states=lend, reclaim_states=reclaim)
            forward = e._forward

            def check(*args, **kw):
                self.assertFalse(held & ({r.slot for r in e.running} | set(e.free_slots) | set(e.spare_slots) | set(e.copies)))
                self.assertEqual(len(held) + len(e.free_slots) + len(e.spare_slots) + len(e.running), total)
                self.assertGreaterEqual(total - len(held), min(total, 3 * len(e.running)))
                most.append((len(e.running), len(held)))
                return forward(*args, **kw)
            e._forward = check
            reqs = self.random_requests(40)
            e._share_states()
            self.assertEqual(len(held), total - 3)
            for r, at in zip(reqs, sorted(max(0, self.rng.randrange(-100, 100)) for _ in reqs)):
                r.at = at
            step, todo = 0, list(reqs)
            while e.waiting or e.running or todo:
                while todo and todo[0].at <= step:
                    e.waiting.append(todo.pop(0))
                e._step()
                step += 1
            for r in reqs:
                ids = list(r.prompt_ids)
                for _ in range(r.params.max_tokens):
                    ids.append(next_token(ids))
                self.assertEqual(r.all_ids, ids)
            e._share_states()
            self.assertEqual(len(held), total - 3)
            self.assertEqual(sorted([*held, *e.free_slots, *e.spare_slots]), list(range(total)))
            if seqs > 1:
                self.assertIn((1, total - 3), most)
                self.assertEqual(min(n for _, n in most), 0)

    def test_extra_slots(self):
        for seqs, extra in ((1, 2), (2, 2), (8, 8), (12, 4), (16, 0), (64, 0)):
            self.engine(seqs)
            self.assertEqual(self.e._extra_slots(), extra)
        self.engine(1, spare=2, rows=4)
        self.run_all(self.random_requests(2, (150, 150)))
        self.assertGreater(self.e.stats["spec_accepted"], 0)
        self.assertEqual(len(self.e.prefix.entries), 2)


class AnswersTest(FakeEngineTest):
    """The state at the end of an answer stays in the prefix cache."""

    def turn(self, ids, answer, more=20):
        """`more` new tokens and an answer after ids. -> the request"""
        r = self.request(ids + [self.rng.randrange(1000) for _ in range(more)], answer)
        self.run_all([r])
        return r

    def test_next_turn_starts_from_it(self):
        for wrong in (0, 0.2, 1):
            self.engine(rows=8, wrong=wrong)
            ids = []
            for turn in range(6):
                r = self.turn(ids, 150 + 7 * turn)
                if ids:       # all but the last step's tokens, and the last block's
                    self.assertGreaterEqual(r.cached_tokens, len(ids) - 1 - 16 - 63)
                ids = r.all_ids

    def test_answer_cut_by_a_stop_string(self):
        """The next turn repeats a part of the answer only, which ends after the entry or before it."""
        self.engine(rows=8)
        a = self.turn([], 300)
        b = self.turn(a.all_ids[:-10], 5)
        self.assertGreaterEqual(b.cached_tokens, 192)
        c = self.turn(a.all_ids[:100], 5)
        self.assertEqual(c.cached_tokens, 0)

    def test_several_requests_at_once(self):
        for n in (2, 5, 8, 16):
            self.engine(rows=32)
            first = self.random_requests(n, (100, 200))
            self.run_all(first)
            kept = [r.copy_pos > 0 for r in first]
            self.assertGreaterEqual(sum(kept), min(n, 16 - 2 * n if n <= 8 else 0))
            again = [self.request(r.all_ids + [1, 2, 3], 30) for r in first]
            self.run_all(again)
            if n <= 5:
                self.assertTrue(all(r.cached_tokens >= len(f.all_ids) - 80 for r, f in zip(again, first)))

    def test_conversations_keep_one_entry_each(self):
        """Taking turns, 8 of them fit into 8 rows, though each turn makes two entries."""
        self.engine(rows=8)
        chats = [[] for _ in range(8)]
        for turn in range(12):       # up to 3,000 tokens
            for i, ids in enumerate(chats):
                r = self.turn(ids, 150, more=100)
                self.assertEqual(r.cached_tokens > 0, turn > 0)
                chats[i] = r.all_ids

    def test_conversations_without_their_thoughts(self):
        """The next turns leave the answers out: they start from the end of the last prompt, so that is what stays."""
        self.engine(rows=16)
        chats = [[] for _ in range(8)]
        for turn in range(8):
            for i, ids in enumerate(chats):
                r = self.turn(ids, 150, more=100)
                if turn > 2:
                    self.assertEqual(r.cached_tokens, (len(ids) - 1) // 64 * 64)
                chats[i] = r.prompt_ids
                self.assertEqual(self.e.prefix.answers_come_back, turn == 0)
        self.turn(r.all_ids, 5)
        self.assertTrue(self.e.prefix.answers_come_back)
        self.turn(r.prompt_ids, 5, more=0)       # the same question again tells nothing
        self.assertTrue(self.e.prefix.answers_come_back)

    def test_last_turn_again(self):
        """In a long conversation the entries of the first turns make room for new ones, not those of the last turn."""
        self.engine(rows=4)
        ids = []
        for turn in range(12):
            r = self.turn(ids, 150, more=100)
            ids = r.all_ids
        self.assertEqual(self.turn(r.prompt_ids, 5, more=0).cached_tokens, len(r.prompt_ids) // 64 * 64)

    def test_long_prompt_outlives_its_continuations(self):
        """An entry that takes long to compute again is not dropped for the cheap ones after it, nor for them being there."""
        self.engine(rows=4)
        doc = [self.rng.randrange(1000) for _ in range(3000)]
        ids = self.turn(doc, 100, more=0).all_ids
        for _ in range(3):
            ids = self.turn(ids, 100).all_ids
        self.assertEqual(self.turn(doc, 5).cached_tokens, 2944)
        self.engine(rows=4)
        for more in (70, 70, 3000, 70):
            r = self.turn([], 100 if more == 3000 else 5, more)
            doc = r.prompt_ids if more == 3000 else doc
        self.assertEqual(self.turn(doc, 5).cached_tokens, 2944)

    def test_new_requests_take_slots_with_copies(self):
        m = self.engine(4, rows=8, drafts=(0, 0))
        first = self.random_requests(2, (200, 200))
        self.run_all(first + self.random_requests(2, (120, 120)), [0, 0, 130, 130])
        self.assertEqual(m.steps[130][:2], [1, 1])
        self.run_all([self.request(r.all_ids + [1, 2, 3], 30) for r in first])


if __name__ == "__main__":
    unittest.main()
