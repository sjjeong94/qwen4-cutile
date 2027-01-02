"""How the engine drafts with hl-drafter (engine/hl.py), with a stand-in for its package. Host only."""

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from qwen4_cutile.engine import engine as E
from qwen4_cutile.engine.hl import HLDrafter
from qwen4_cutile.engine.request import Request, SamplingParams


class FakeSession:
    """Counts up from the last token, and is sure of it or not."""
    sure = 0.9

    def __init__(self, ids):
        self.ids = list(ids)

    def __len__(self):
        return len(self.ids)

    def commit(self, tokens):
        self.ids += tokens

    def draft(self, max_tokens, min_chain_prob, prefix=()):
        last = [*self.ids, *prefix][-1]
        return [last + 1 + i for i in range(max_tokens)], [0.9] * max_tokens

    def second(self, guide):
        return self.ids[-1] + 1, self.ids[-1] + 2, self.sure

    def combine(self, guide, tokens, probs, max_tokens, min_chain_prob):
        self.asked = guide, tokens, probs, max_tokens, min_chain_prob
        return [*tokens, *self.draft(2, 0, tokens)[0]], None


def engine(passes):
    """An engine whose MTP gives these (token, probability), one a pass."""
    e = object.__new__(E.Engine)
    todo, e.read, e.fed = list(passes), [], []
    e.config = SimpleNamespace(speculative=True, spec_max_batch=16, spec2_max_batch=8, num_spec_tokens=3, draft="mtp", block_size=64)
    e.model_cls = SimpleNamespace(decode_tokens=16)
    e.hl = object.__new__(HLDrafter)
    e.hl.other, e.hl.drafter = "mtp", SimpleNamespace(session=FakeSession)
    e.model = SimpleNamespace(mtp_step=lambda batch, *a: SimpleNamespace(logits=None, hidden=None))
    e.cache = None
    e._greedy_p = lambda logits, n, ids: [todo.pop(0)]
    e._read_ahead = lambda reqs, copies: e.read.append(copies[reqs[0].id])
    e._grow = lambda r, upto: True
    e._seq = lambda r, tokens, start, **k: e.fed.append((tokens, start))
    e._num_active = lambda: 1
    return e


def request():
    r = Request([1, 2, 3], SamplingParams(max_tokens=50), None)
    r.output_ids.append(10)
    r.num_cached = 3
    return r


class HLTest(unittest.TestCase):
    def setUp(self):
        for name, new in (("ForwardBatch", lambda seqs, bs: SimpleNamespace(padded_tokens=16)), ("_padded", lambda *a: None)):
            p = mock.patch.object(E, name, new)
            p.start()
            self.addCleanup(p.stop)

    def draft(self, passes, sure=0.9):
        e, r = engine(passes), request()
        with mock.patch.object(FakeSession, "sure", sure):
            e._draft_hl(r, SimpleNamespace(logits=None, hidden=None), 0, None, None)
        return e, r

    def test_it_ends_the_passes_where_it_is_sure(self):
        e, r = self.draft([(11, 0.9)])
        self.assertEqual(r.hl.asked, ("mtp", [11], [0.9], 15, HLDrafter.CHAIN["mtp"]))
        self.assertEqual((r.drafts, e.fed), ([11, 12, 13], []))
        self.assertEqual(len(e.read), 1)             # all of it was guessed

    def test_the_mtp_goes_on_where_it_is_not_sure_or_disagrees(self):
        e, r = self.draft([(11, 0.9), (12, 0.9), (13, 0.9)], sure=0.5)
        self.assertEqual(r.hl.asked[1], [11, 12, 13])
        self.assertEqual(e.fed, [([11], 3), ([12], 4)])
        e, r = self.draft([(50, 0.9), (51, 0.9), (70, 0.9)])
        self.assertEqual(r.hl.asked[1], [50, 51, 70])
        self.assertEqual([x[:3] for x in e.read], [[11, 12, 13], [50, 51, 52], [50, 51, 70]])

    def test_unlikely_drafts_end_the_passes(self):
        self.assertEqual(self.draft([(50, 0.4)])[1].hl.asked[1], [50])
        self.assertEqual(self.draft([(50, 0.7), (51, 0.7)])[1].hl.asked[1], [50, 51])

    def test_only_a_request_that_runs_alone(self):
        e, r = engine([]), request()
        self.assertTrue(e._uses_hl([r]))
        self.assertFalse(e._uses_hl([r, r]))
        e._num_active = lambda: 2
        self.assertFalse(e._uses_hl([r]))
        e.hl = None
        self.assertFalse(e._uses_hl([r]))

    def test_a_session_has_all_tokens(self):
        e, r = engine([]), request()
        self.assertEqual(e.hl.session(r).ids, [1, 2, 3, 10])
        r.output_ids += [11, 12]
        self.assertEqual(e.hl.session(r).ids, [1, 2, 3, 10, 11, 12])
        self.assertEqual(e.hl.session(r).ids, [1, 2, 3, 10, 11, 12])

    def test_without_the_package(self):
        with mock.patch.dict(sys.modules, {"hl_drafter": None}), self.assertRaisesRegex(ImportError, "speculative-decoding.md"):
            HLDrafter("tables", "model", "mtp")


if __name__ == "__main__":
    unittest.main()
