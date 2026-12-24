"""Expert scales: f32 in the disk cache, pairs of bf16 in memory. Host only."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from qwen4_cutile.kernels.gemm import G4
from qwen4_cutile.kernels.qwen4 import pack_scales, unpack_scales
from qwen4_cutile.model.qwen4 import _read_scales, dequantize_expert
from qwen4_cutile.runtime.safetensors_io import bf16_to_f32, f32_to_bf16


def scales(*shape):
    return np.random.default_rng(0).uniform(1e-4, 1e-2, shape).astype(np.float32)


class ExpertScalesTest(unittest.TestCase):
    def test_pack_rounds_to_bf16(self):
        st = scales(3, 4, 6)
        s = pack_scales(st)
        self.assertEqual((s.shape, s.dtype), ((3, 2, 6), np.int32))
        np.testing.assert_array_equal(unpack_scales(s), bf16_to_f32(f32_to_bf16(st)))
        self.assertLess(np.abs(unpack_scales(s) / st - 1).max(), 2.0**-8)

    def test_read_scales(self):
        st = scales(2, 3, 4, 7)      # layers, experts, groups, rows
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "s.bin"
            st.tofile(path)
            got = np.zeros((2, 3, 2, 7), np.int32)
            _read_scales(path, got, 4)
            np.testing.assert_array_equal(got, pack_scales(st))
            with self.assertRaises(ValueError):      # a truncated file
                _read_scales(path, np.zeros((3, 3, 2, 7), np.int32), 4)

    def test_dequantize_is_the_same_from_disk_and_from_memory(self):
        rng = np.random.default_rng(1)
        disk = {k: rng.integers(0, 256, (1, 1, 4, G4), np.uint8) for k in ("gu_p", "dn_p")}
        disk |= {k: scales(1, 1, 2, 4) for k in ("gu_s", "dn_s")}
        memory = {k: pack_scales(v) if k.endswith("_s") else v for k, v in disk.items()}
        for a, b in zip(dequantize_expert(disk, 0, 0), dequantize_expert(memory, 0, 0)):
            self.assertTrue(a.any())
            np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
