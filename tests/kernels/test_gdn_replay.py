"""Rolling back a verify step's recurrent state (kernels/gdn.py): replayed tokens give the state bit for bit."""

import unittest

import numpy as np

from qwen4_cutile.kernels import gdn
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

HK, HV, D, SLOTS = 4, 8, 128, 6


class ReplayTest(unittest.TestCase):
    def test_replay_equals_running_only_the_kept_tokens(self):
        dev.device().set_current()
        rng = np.random.default_rng(0)
        up = lambda *shape: DT.from_numpy(rng.standard_normal(shape).astype(np.float32), "bf16")
        info = lambda rows: DT.from_numpy(np.array(rows + [(0,) * 5] * (16 - len(rows)), np.int32))
        A_log, dt_bias, qkv, ba = up(HV), up(HV), up(16, 2 * HK + HV, D), up(16, 2 * HV)
        start = up(SLOTS, HV, D, D)

        def run(rows, *backup):
            """backup: the inputs, and where the states at the start go if that is not a free slot."""
            state, out = DT.empty(start.shape, "bf16"), DT.empty((16, HV, D), "bf16")
            state.copy_(start)
            gdn.delta_rule_recurrent(qkv, ba, A_log, dt_bias, state, info(rows), out, HK, HV, D, n_seqs=len(rows),
                                     backup=(*(backup[1:] or [state]), *backup[0]) if backup else None)
            return state, out.numpy()[: sum(r[2] for r in rows)]

        # slot 2 verifies 4 tokens, slot 1 decodes one, slot 0 verifies 3
        inputs = DT.empty((5, 2 * HK + HV, D), "bf16"), DT.empty((5, 2 * HV), "bf16")
        states = DT.empty((2, HV, D, D), "bf16")
        rows = [(2, 0, 4, 0, 0), (1, 4, 1, -1, 0), (0, 5, 3, 3, 1)]
        plain, want = run(rows)
        state, out = run(rows, inputs, states)
        np.testing.assert_array_equal(out, want)
        np.testing.assert_array_equal(state.numpy(raw=True), plain.numpy(raw=True))
        for a, b in ((1, 1), (2, 2), (3, 1)):
            state, _ = run(rows, inputs, states)
            gdn.delta_rule_replay(A_log, dt_bias, state, info([(0, 3, b, -1, 1), (2, 0, a, -1, 0)]), (states, *inputs), HK,
                                  HV, D, 2)
            want, _ = run([(2, 0, a, -1, 0), (1, 4, 1, -1, 0), (0, 5, b, -1, 0)])
            np.testing.assert_array_equal(state.numpy(raw=True), want.numpy(raw=True))
        # as the engine does it: the states at the start go to free slots (3 and 4), and the one after some of the tokens
        # to the slot itself or to another (5)
        rows = [(2, 0, 4, 0, 4), (1, 4, 1, -1, 0), (0, 5, 3, 3, 3)]
        for dst in (2, 5):
            for a in (1, 2, 3):
                state, out = run(rows, inputs)
                want = state.numpy(raw=True).copy()
                np.testing.assert_array_equal(want[:3], plain.numpy(raw=True)[:3])
                gdn.delta_rule_replay(A_log, dt_bias, state, info([(dst, 0, a, -1, 4)]), (state, *inputs), HK, HV, D, 1)
                want[dst] = run([(2, 0, a, -1, 0)])[0].numpy(raw=True)[2]
                np.testing.assert_array_equal(state.numpy(raw=True), want)


if __name__ == "__main__":
    unittest.main()
