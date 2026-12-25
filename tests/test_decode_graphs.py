"""Which captured decode graphs are kept (Qwen4Model._graph_step), and the attention workspace they need
(_decode_plan), with a fake device. Host only."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from qwen4_cutile.kernels.common import pad16
from qwen4_cutile.model import qwen4
from qwen4_cutile.model.qwen4 import Qwen4Model


class DecodeGraphsTest(unittest.TestCase):
    def setUp(self):
        for name in ("dev", "Arena", "_DecodeGraph"):
            p = mock.patch.object(qwen4, name)
            fake = p.start()
            self.addCleanup(p.stop)
        # a new graph per capture
        fake.side_effect = lambda *a: mock.MagicMock()
        qwen4.dev.stream().create_graph_builder().complete.side_effect = lambda: mock.MagicMock()
        m = self.m = Qwen4Model.__new__(Qwen4Model)
        m._graphs, m._arena, m._graph_cache, m.experts = {}, None, None, mock.MagicMock()
        m._backups = m._sparse = lambda *a: None
        m._host_rows = m._decode_plan = mock.MagicMock()
        m._body = mock.MagicMock(return_value=("logits", "hidden"))
        self.cache = object()

    def step(self, n, logits=True):
        batch = SimpleNamespace(block_tables=np.zeros((16, 16)), padded_tokens=16, num_tokens=n, num_seqs=1,
                                logit_rows=np.zeros(16) if logits else None)
        self.m._graph_step(batch, self.cache, None, {})
        return self.m._graphs[next(k for k in self.m._graphs if k[0] == n and k[-1] == (not logits))]

    def test_captured_at_the_second_step(self):
        self.assertEqual(self.step(1), "seen")
        g = self.step(1)
        g.graph.launch.assert_called_once()
        self.assertIs(self.step(1), g)
        self.assertEqual(g.graph.launch.call_count, 2)

    def test_steps_without_logits_have_their_own(self):
        """A single token in the middle of a prompt."""
        self.step(1)
        g = self.step(1)
        self.assertEqual(self.step(1, logits=False), "seen")
        self.assertIsNot(self.step(1, logits=False), g)
        self.assertIs(self.step(1), g)

    def test_the_least_recently_used_graph_makes_room(self):
        with mock.patch.object(Qwen4Model, "MAX_GRAPHS", 3):
            graphs = {}
            for n in (1, 2, 3):
                self.step(n)
                graphs[n] = self.step(n)
            self.step(1)                                        # now 2 is the oldest
            self.step(4)                                        # an eager step needs no room
            graphs[2].graph.close.assert_not_called()
            self.step(4)
            graphs[2].graph.close.assert_called_once()
            for n in (1, 3):
                graphs[n].graph.close.assert_not_called()
                self.assertIs(self.step(n), graphs[n])
            self.assertEqual(sum(g != "seen" for g in self.m._graphs.values()), 3)
            self.assertEqual(self.step(2), "seen")              # starts over


class DecodePlanTest(unittest.TestCase):
    def test_workspace_of_long_contexts(self):
        """Only attention over all keys has a workspace. From about 60K tokens on it did not fit into the graphs' arena."""
        m = Qwen4Model.__new__(Qwen4Model)
        m.cfg = SimpleNamespace(num_attention_heads=16, num_key_value_heads=2, head_dim=256, indexer_budget=2048,
                                indexer_group=4)
        sizes = []
        with mock.patch.object(qwen4.DT, "empty", lambda shape, dtype: sizes.append(4 * math.prod(shape))):
            for tokens in (1, 2051, 2052, 60000, 126000, 500000):
                sizes.clear()
                batch = SimpleNamespace(decode_info=object(), num_decode=16, max_pos=tokens - 1)
                (splits, _), ws = m._decode_plan(batch, pad16(-(-tokens // 64)))
                self.assertEqual((splits > 1, bool(sizes), ws is not None), (tokens <= 2051,) * 3, tokens)
                self.assertLess(sum(sizes), 8 * 2**20)


if __name__ == "__main__":
    unittest.main()
