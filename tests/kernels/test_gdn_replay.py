"""Rolling back a verify step's recurrent state (kernels/gdn.py): replayed tokens give the state bit for bit."""

import unittest

import numpy as np

from qwen4_cutile.kernels import gdn
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

HK, HV, D, SLOTS = 4, 8, 128, 3


class ReplayTest(unittest.TestCase):
    def test_replay_equals_running_only_the_kept_tokens(self):
        dev.device().set_current()
        rng = np.random.default_rng(0)
        up = lambda *shape: DT.from_numpy(rng.standard_normal(shape).astype(np.float32), "bf16")
        info = lambda rows: DT.from_numpy(np.array(rows + [(0,) * 5] * (16 - len(rows)), np.int32))
        A_log, dt_bias, qkv, ba = up(HV), up(HV), up(16, 2 * HK + HV, D), up(16, 2 * HV)
        start = up(SLOTS, HV, D, D)

        def run(rows, backup=None):
            state, out = DT.empty(start.shape, "bf16"), DT.empty((16, HV, D), "bf16")
            state.copy_(start)
            gdn.delta_rule_recurrent(qkv, ba, A_log, dt_bias, state, info(rows), out, HK, HV, D, n_seqs=len(rows),
                                     backup=backup)
            return state, out.numpy()[: sum(r[2] for r in rows)]

        # slot 2 verifies 4 tokens, slot 1 decodes one, slot 0 verifies 3
        backup = DT.empty((2, HV, D, D), "bf16"), DT.empty((5, 2 * HK + HV, D), "bf16"), DT.empty((5, 2 * HV), "bf16")
        rows = [(2, 0, 4, 0, 0), (1, 4, 1, -1, 0), (0, 5, 3, 3, 1)]
        plain, want = run(rows)
        state, out = run(rows, backup)
        np.testing.assert_array_equal(out, want)
        np.testing.assert_array_equal(state.numpy(raw=True), plain.numpy(raw=True))
        for a, b in ((1, 1), (2, 2), (3, 1)):
            state, _ = run(rows, backup)
            gdn.delta_rule_replay(A_log, dt_bias, state, info([(0, 3, b, -1, 1), (2, 0, a, -1, 0)]), backup, HK, HV, D, 2)
            want, _ = run([(2, 0, a, -1, 0), (1, 4, 1, -1, 0), (0, 5, b, -1, 0)])
            np.testing.assert_array_equal(state.numpy(raw=True), want.numpy(raw=True))


if __name__ == "__main__":
    unittest.main()
