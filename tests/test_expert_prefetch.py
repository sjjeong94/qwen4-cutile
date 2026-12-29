"""Copying experts in for a prefill step (ExpertStore.begin_prefill .. end_prefill) and between decode steps
(maintain): who owns each slot and what it holds, with fake streams and copies. Host only."""

import unittest
from unittest import mock

import numpy as np

from qwen4_cutile.model import qwen4
from qwen4_cutile.model.qwen4 import ExpertStore


class Copies:
    """The copy stream's copies up to an event. `flying`: slots whose copy no kernel may count on yet."""

    def __init__(self, flying, done=True):
        self.flying, self.slots, self.done = flying, set(flying), done

    def sync(self):
        self.flying -= self.slots

    @property
    def is_done(self):
        if self.done:
            self.sync()
        return self.done


class ExpertPrefetchTest(unittest.TestCase):
    L, E, S = 6, 32, 80      # the last layer is the MTP's

    def setUp(self):
        self.flying = set()
        stream = mock.MagicMock()
        stream.wait = lambda ev: ev.sync() if isinstance(ev, Copies) else None
        patch = mock.patch.object(qwen4.dev, "stream", return_value=stream)
        patch.start()
        self.addCleanup(patch.stop)
        st = self.st = ExpertStore.__new__(ExpertStore)
        st.main_layers, st.L, st.E, st.num_slots = self.L - 1, self.L, self.E, self.S
        st.first_state = st.first_work = st.first_shared = self.S
        st.work = 0
        st._init_table()
        st.spare = np.full((self.L, ExpertStore.SPARE), -1, np.int32)
        st.routes_event, st.K = None, 2
        st.free = list(range(self.S))
        st.hits = st.misses = 0
        st.copy_stream = mock.MagicMock()
        st.copy_stream.record = lambda: Copies(self.flying)
        self.holds, self.copies, self.table = {}, 0, st.slot_of.copy()
        self.kv = []             # shared slots the KV cache has now

        def copy(keys, slots, stream):
            for key, s in zip(keys, slots):
                copy_one(*divmod(int(key), self.E), int(s), stream)

        def copy_one(i, e, s, stream):
            self.assertNotIn(s, self.kv, "overwrote KV")
            self.flying.discard(s)
            if stream is st.copy_stream:   # copies on the compute stream are ordered with the table's upload
                self.flying.add(s)
                # (its own entry may be there already: the GEMMs that read it wait for the copy)
                self.assertLessEqual(set(zip(*np.nonzero(self.table == s))), {(i, e)}, "overwrote a slot in use")
            self.holds[s] = (i, e)
            self.copies += 1
        def move(src, dst):
            self.assertFalse(set(dst.tolist()) & set(self.kv + st.ring))
            for a, b in zip(src.tolist(), dst.tolist()):
                self.holds[b] = self.holds[a]
        st._copy, st._move = copy, move
        st._upload = lambda: self.table.__setitem__(slice(None), st.slot_of)
        for i in range(self.L):
            for e in range(self.S // self.L):
                s = st.free.pop()
                copy_one(i, e, s, None)
                st._enter([i * self.E + e], [s])
        st._upload()

    def cached(self):
        """{(layer, expert): slot} of the experts that can be evicted."""
        st = self.st
        return {divmod(int(st.key_at[s]), self.E): int(s) for s in np.nonzero(st.used_at != st.NEVER)[0]}

    def check(self, whole=False):
        st = self.st
        for i, e in zip(*np.nonzero(self.table >= 0)):
            if (i, e) not in st.uncopied:
                self.assertEqual(self.holds[self.table[i, e]], (i, e))
        owned = list(self.cached().values()) + st.free + st.spare[st.spare >= 0].tolist() + [
            int(s) for *_, slots in st.pending for s in slots]
        for key, s in self.cached().items():
            self.assertEqual(st.slot_of[key], s)
        owned += list(range(st.first_work, st.first_work + st.taken)) + self.kv + st.ring + [s for _, d in st.staged.values() for s in d.values()]
        self.assertEqual(sorted(owned), list(range(self.S)))
        if whole:
            self.assertEqual((st.ring, st.staged, st.uncopied), ([], {}, {}))
            self.assertEqual(self.cached(), {(i, e): st.slot_of[i, e] for i, e in zip(*np.nonzero(st.slot_of >= 0))})

    def layer(self, i, used, tiles, fail=False, rows=None):
        """What Qwen4Model._moe does; checks that a group's experts are in place when its GEMMs start."""
        groups = self.st.ensure(i, used, tiles, tiles if rows is None else rows)
        self.assertEqual(sorted(j for g, _ in groups for j in g), list(range(len(used))))
        self.check()
        for g, group in groups:
            if fail and isinstance(group, list):
                raise RuntimeError
            self.st.ready(group)
            for e in used[g]:
                self.read(i, e)
        self.st.prefetch(i + 1)
        self.check()

    def read(self, i, e) -> bool:
        """A kernel looks an expert up: is it on the GPU?"""
        s = self.table[i, e]
        if s >= 0:
            self.assertEqual(self.holds[s], (i, e))
            self.assertNotIn(s, self.flying)
        return s >= 0

    def chunk(self, rng, tokens, stop=None, between=0.0):
        """between: how often a decode step runs after a layer."""
        self.st.begin_prefill(tokens)
        self.check()
        try:
            for i in range(self.st.main_layers):
                used = np.sort(rng.permutation(self.E)[: rng.integers(1, self.E + 1)])
                self.layer(i, used, rng.integers(1, 8, len(used)), fail=i == stop)
                while rng.random() < between:
                    self.st.settle(i)
                    self.decode_step(rng, int(rng.integers(1, 3)), int(rng.choice([1, 4])))
                    if rng.random() < 0.7:      # (or before the next decode step)
                        self.st.maintain()
                        self.check()
        except RuntimeError:
            pass
        finally:
            self.st.end_prefill()
        self.check(whole=True)

    def test_slots_stay_consistent(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            self.chunk(rng, int(rng.choice([17, 100, 300, 4096])))
            self.st.begin_prefill(100, self.L - 1, self.L - 1)       # the MTP's pass
            self.layer(self.L - 1, np.arange(9), np.full(9, 5))
            self.st.end_prefill()
            self.check(whole=True)

    def decode_step(self, rng, tokens, seqs):
        """A decode step as the device runs it: reads the table, fills spare slots; then the read-back."""
        st = self.st
        st.maintain()
        self.check()
        used = np.stack([np.concatenate([rng.permutation(self.E)[: st.K] for _ in range(tokens)])
                         for _ in range(self.L)]).astype(np.int32)
        fill = np.full_like(st.spare, -1)
        for e in used[-1]:
            self.read(self.L - 1, e)
        for i in range(st.main_layers):
            miss = [e for e in dict.fromkeys(used[i].tolist()) if not self.read(i, e)]
            for r, e in enumerate(miss[: ExpertStore.SPARE]):
                self.assertFalse((self.table == st.spare[i, r]).any())
                fill[i, r], self.holds[st.spare[i, r]] = e, (i, e)
        st.routes_host, st.fill_host = used, fill
        st.routes_event, st.routes_n, st.routes_seqs = mock.MagicMock(), tokens, seqs

    def test_decode_steps_keep_every_slot(self):
        """Experts stored by the GEMMs, asynchronous copies that finish later or in between, prefills. With as few slots as any
        step can do with."""
        rng, st = np.random.default_rng(2), self.st
        st.spare = np.array([[st._take_slots(1)[0] if i < st.main_layers and r < 2 else -1
                              for r in range(ExpertStore.SPARE)] for i in range(self.L)], np.int32)
        st._upload()
        st.copy_stream.record = lambda: Copies(self.flying, bool(rng.random() < 0.4))
        with mock.patch.multiple(ExpertStore, SPARE=2, MAX_ADMIT=30):
            self.assertEqual(st._least(0, 0), self.S)
            for n in range(300):
                for ev, *_ in st.pending:
                    ev.done |= bool(rng.random() < 0.4)
                seqs = int(rng.choice([1, 4]))
                self.decode_step(rng, seqs if seqs > 1 else int(rng.integers(1, 5)), seqs)
                if n % 20 == 19:
                    st.maintain()
                    self.chunk(rng, 100)

    def test_decode_steps_between_the_layers_of_a_prefill_step(self):
        """Also of the MTP's pass after it, and when the step fails."""
        rng, st = np.random.default_rng(5), self.st
        st.spare = np.array([[st._take_slots(1)[0] if i < st.main_layers and r < 2 else -1
                              for r in range(ExpertStore.SPARE)] for i in range(self.L)], np.int32)
        st._upload()
        st.copy_stream.record = lambda: Copies(self.flying, bool(rng.random() < 0.4))
        stored, ensure = 0, st.ensure

        def count(i, *args):
            nonlocal stored
            stored += sum(st.slot_of[i, e] >= 0 for e in st.staged.get(i, (None, {}))[1])
            return ensure(i, *args)
        st.ensure = count
        with mock.patch.object(ExpertStore, "SPARE", 2):
            for n in range(300):
                for ev, *_ in st.pending:
                    ev.done = True
                self.decode_step(rng, int(rng.integers(1, 5)), 1)
                self.chunk(rng, int(rng.choice([17, 100, 300, 4096])), between=0.6, stop=rng.integers(5) if n % 7 == 6 else None)
                st.begin_prefill(100, self.L - 1, self.L - 1)
                self.layer(self.L - 1, np.arange(9), np.full(9, 5))
                st.end_prefill()
        self.assertGreater(stored, 100)     # an expert that was copied ahead as well

    def test_slots_shared_with_the_kv_cache(self):
        """Blocks lent and taken back between random decode and prefill steps, up to all of them."""
        rng, st, n_shared = np.random.default_rng(3), self.st, 16
        st.first_state = st.first_work = st.first_shared = self.S - n_shared
        st._drop(np.array([s for s in self.cached().values() if s >= st.first_shared]))
        st.free = [s for s in st.free if s < st.first_shared]
        self.kv = list(range(st.first_shared, self.S))
        st.spare = np.array([[st._take_slots(1, own=True)[0] if i < st.main_layers and r < 2 else -1
                              for r in range(ExpertStore.SPARE)] for i in range(self.L)], np.int32)
        st._upload()

        def zero(s):
            self.assertFalse((self.table == s).any(), "zeroed before the table was uploaded")
            self.assertFalse((st.spare == s).any())
            self.assertNotIn(s, [x for *_, slots in st.pending for x in slots])
            self.holds[s] = None
        st._zero = zero
        st.copy_stream.record = lambda: Copies(self.flying, bool(rng.random() < 0.4))
        cached = spare = 0
        with mock.patch.object(ExpertStore, "SPARE", 2):
            for n in range(400):
                for ev, *_ in st.pending[:-1]:     # (this store is small: copies end within two steps)
                    ev.done = True
                if self.kv and rng.random() < 0.5:
                    k = int(rng.integers(1, len(self.kv) + 1))
                    given, self.kv = self.kv[:k], self.kv[k:]
                    st.lend([s - st.first_shared for s in given])
                lent = n_shared - len(self.kv)
                if lent and rng.random() < 0.5:
                    k = lent if rng.random() < 0.3 else int(rng.integers(1, lent + 1))
                    back = st.reclaim(k)
                    self.assertEqual(len(set(back)), k)
                    self.kv += [b + st.first_shared for b in back]
                self.check()
                self.decode_step(rng, int(rng.integers(1, 3)), int(rng.choice([1, 4])))
                spare += (st.spare >= st.first_shared).sum()
                cached += sum(s >= st.first_shared for s in self.cached().values())
                if n % 20 == 19:
                    st.maintain()
                    self.chunk(rng, 100)
        self.assertGreater(min(cached, spare), 400)      # lent slots do hold experts, and the GEMMs store some there

    def test_slots_shared_with_the_workspace(self):
        """Prefill steps take work slots for their temporaries; decode steps in between get them back."""
        rng, st = np.random.default_rng(4), self.st
        st.work, st.first_state, st.first_work = 12, self.S - 12, self.S - 12
        self.addCleanup(setattr, qwen4.Workspace, "current", None)
        st.pool = {k: qwen4.DT(None, 1 << 20, (self.S * 2, 256), (256, 1), "u8") for k in ("a", "b")}
        st.shapes = {k: (2, 256) for k in st.pool}
        st.spare = np.array([[st._take_slots(1, own=True)[0] if i < st.main_layers and r < 2 else -1
                              for r in range(ExpertStore.SPARE)] for i in range(self.L)], np.int32)
        st._upload()
        st.copy_stream.record = lambda: Copies(self.flying, bool(rng.random() < 0.4))
        cached = spare = 0
        with mock.patch.object(ExpertStore, "SPARE", 2):
            for n in range(200):
                self.decode_step(rng, int(rng.integers(1, 3)), 1)
                if rng.random() < 0.8:      # (or the step that needs the work slots comes first)
                    st.maintain()
                spare += (st.spare >= st.first_work).sum()
                cached += sum(s >= st.first_work for s in self.cached().values())
                if n % 5 == 4:
                    st.maintain()
                    hot = max(self.cached().values(), key=lambda s: st.used_at[s])
                    hot = divmod(int(st.key_at[hot]), self.E)
                    for k in sorted(rng.integers(1, 13, 2).tolist()):
                        st.workspace(k)
                        self.check()
                        self.assertGreaterEqual(st.slot_of[hot], 0)            # moved, not dropped
                        self.assertFalse((self.table >= st.first_work)[(self.table < st.first_work + st.taken)].any())
                    for t in range(st.taken):       # the step writes over them
                        self.holds[st.first_work + t] = None
                    self.chunk(rng, 100)
                    st.workspace(0)
                    self.check(whole=True)
        self.assertGreater(cached, 400)

    def test_slots_shared_with_states(self):
        """State slots lent and taken back between random steps: their experts move, the most recently used ones first."""
        rng, st, per = np.random.default_rng(5), self.st, 4
        st.per_state, st.first_state = per, self.S - 4 * per
        st._drop(np.array([s for s in self.cached().values() if s >= st.first_state]))
        st.free = [s for s in st.free if s < st.first_state]
        slots = lambda j: list(range(st.first_state + j * per, st.first_state + (j + 1) * per))
        used, lent = [0, 1, 2, 3], []
        self.kv = [s for j in used for s in slots(j)]       # (nothing may be written there)
        st.spare = np.array([[st._take_slots(1, own=True)[0] if i < st.main_layers and r < 2 else -1
                              for r in range(ExpertStore.SPARE)] for i in range(self.L)], np.int32)
        st._upload()
        st.copy_stream.record = lambda: Copies(self.flying, bool(rng.random() < 0.4))
        cached = spare = 0
        with mock.patch.object(ExpertStore, "SPARE", 2):
            for n in range(400):
                for ev, *_ in st.pending[:-1]:
                    ev.done = True
                if used and rng.random() < 0.5:
                    out = [used.pop(int(rng.integers(len(used)))) for _ in range(int(rng.integers(1, len(used) + 1)))]
                    lent += out
                    self.kv = [s for j in used for s in slots(j)]
                    st.lend_states(out)
                if lent and rng.random() < 0.5:
                    st.maintain()
                    hot = max(self.cached().values(), key=lambda s: st.used_at[s])
                    hot = divmod(int(st.key_at[hot]), self.E)
                    back = [lent.pop(int(rng.integers(len(lent)))) for _ in range(int(rng.integers(1, len(lent) + 1)))]
                    st.reclaim_states(back)
                    self.assertGreaterEqual(st.slot_of[hot], 0)
                    used += back
                    self.kv = [s for j in used for s in slots(j)]
                    self.assertFalse(np.isin(self.table, self.kv).any() or np.isin(st.spare, self.kv).any())
                    self.assertFalse(self.flying & set(self.kv))
                    for s in self.kv:
                        self.holds[s] = None
                self.check()
                self.decode_step(rng, int(rng.integers(1, 3)), int(rng.choice([1, 4])))
                spare += (st.spare >= st.first_state).sum()
                cached += sum(s >= st.first_state for s in self.cached().values())
                if n % 20 == 19:
                    st.maintain()
                    self.chunk(rng, 100)
        self.assertGreater(min(cached, spare), 400)

    def test_popular_experts_while_nothing_runs(self):
        """They come in up to a limit, to free slots and in the place of unpopular ones, and nothing gets lost."""
        rng, st = np.random.default_rng(6), self.st
        st.spare = np.array([[st._take_slots(1)[0] if i < st.main_layers and r < 2 else -1
                              for r in range(ExpertStore.SPARE)] for i in range(self.L)], np.int32)
        st._upload()
        st.copy_stream.record = lambda: Copies(self.flying, bool(rng.random() < 0.4))
        with mock.patch.multiple(ExpertStore, SPARE=2, FILL=20):
            for n in range(100):
                if n % 3:
                    self.chunk(rng, 100)
                self.decode_step(rng, 2, 1)
                st.maintain()                       # (copies the step's misses in)
                st.to_fill = st.FILL
                copies, took = self.copies, 0
                while st.fill(8):
                    self.check(whole=True)
                    self.assertFalse(self.flying)
                    took += 1
                self.assertLessEqual(self.copies - copies, 20)
                self.assertLessEqual(took, 3)
                if self.copies - copies < 20:       # all that is worth it
                    held = st.popular[st.key_at[st.used_at != st.NEVER]].min()
                    self.assertLessEqual(st.popular[st.slot_of.reshape(-1) < 0].max(), ExpertStore.FILL_GAIN * held + 1e-6)
                self.assertFalse(st.fill(8))
        self.assertGreater(self.copies, 500)

    def test_a_failed_step_gives_the_slots_back(self):
        rng = np.random.default_rng(1)
        for n in range(30):
            self.chunk(rng, 100, stop=n % self.st.main_layers)

    def test_each_expert_is_copied_once_and_one_with_many_tiles_stays(self):
        st, few = self.st, ExpertStore.COPY_MIN_TILES - 1
        st.begin_prefill(17)          # 1 expert ahead per layer
        e = next(iter(st.staged[0][1]))
        a, b = [x for x in range(self.E) if st.slot_of[0, x] < 0 and x != e][:2]
        ahead = set(st.staged)
        n, used = self.copies, np.array(sorted((e, a, b)))
        self.layer(0, used, np.where(used == b, few, few + 1), rows=np.zeros(3))
        self.assertEqual(self.copies - n, 2 + (1 not in ahead))
        self.assertTrue((0, e) in self.cached() and (0, a) in self.cached() and (0, b) not in self.cached())
        st.end_prefill()
        self.check(whole=True)

    def test_an_expert_many_tokens_chose_stays(self):
        st = self.st
        st.begin_prefill(1000)
        a, b = [x for x in range(self.E) if st.slot_of[0, x] < 0][:2]
        n = int(1000 * ExpertStore.KEEP_SHARE)
        self.layer(0, np.array([a, b]), np.ones(2, int), rows=np.array([n, n - 1]))
        self.assertTrue((0, a) in self.cached() and (0, b) not in self.cached())
        st.end_prefill()
        self.check(whole=True)

    def test_prefetches_the_most_used_uncached_experts(self):
        st = self.st
        want = np.nonzero(st.slot_of[0] < 0)[0][[3, 7]]
        st.usage[0, want] = 1
        st.begin_prefill(2 * ExpertStore.TOKENS_PER_AHEAD)
        self.assertEqual(sorted(st.staged[0][1]), sorted(want))
        st.end_prefill()


if __name__ == "__main__":
    unittest.main()
