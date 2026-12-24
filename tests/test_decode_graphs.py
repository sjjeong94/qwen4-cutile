"""Which captured decode graphs are kept (Qwen4Model._graph_step), with a fake device. Host only."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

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

    def step(self, n):
        batch = SimpleNamespace(host_seqs=[(0, n)], block_tables=np.zeros((16, 16)), num_backups=0, host_backups={}, padded_tokens=16,
                                num_tokens=n, num_seqs=1)
        self.m._graph_step(batch, self.cache, None, {})
        return self.m._graphs[next(k for k in self.m._graphs if k[0] == (n,))]

    def test_captured_at_the_second_step(self):
        self.assertEqual(self.step(1), "seen")
        g = self.step(1)
        g.graph.launch.assert_called_once()
        self.assertIs(self.step(1), g)
        self.assertEqual(g.graph.launch.call_count, 2)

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


if __name__ == "__main__":
    unittest.main()
