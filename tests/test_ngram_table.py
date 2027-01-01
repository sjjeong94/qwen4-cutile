"""The int4 copy of the n-gram table (on the GPU, a second)."""
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from qwen4_cutile.model import ngram_table as N
from qwen4_cutile.model.qwen4 import Qwen4Model, RowReader
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32, f32_to_bf16

ROWS = 1000 + 12        # (not a multiple of 16)


class NgramTableTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model, self.cache = Path(tmp.name) / "model", Path(tmp.name) / "cache"
        self.model.mkdir()
        env = mock.patch.dict(os.environ, {"SERVE_QWEN4_NGRAM_CACHE": str(self.cache)})
        env.start()
        self.addCleanup(env.stop)
        rng = np.random.default_rng(0)
        # groups of very different sizes, and a row of zeros
        size = np.repeat(rng.uniform(1e-3, 10, (2 * ROWS, N.GROUPS)), N.GROUP, axis=1)
        self.table = f32_to_bf16((rng.standard_normal((2 * ROWS, N.WIDTH)) * size).astype(np.float32))
        self.table[5] = 0
        self.names = ["a", "b"]
        n = ROWS * N.WIDTH * 2
        header = json.dumps({x: {"dtype": "BF16", "shape": [ROWS, N.WIDTH], "data_offsets": [i * n, (i + 1) * n]}
                             for i, x in enumerate(self.names)}).encode()
        (self.model / "m.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + self.table.tobytes())

    def build(self):
        return N.build(self.model, SafetensorsDir(self.model), self.names)

    def test_unpack(self):
        """Each nibble and scale goes to its place."""
        rng = np.random.default_rng(1)
        q, scale = rng.integers(0, 16, (3, N.GROUPS, N.GROUP)), rng.choice([0.5, 1, 2, 0.25], (3, N.GROUPS)).astype(np.float32)
        codes = (q[:, 0::2] | q[:, 1::2] << 4).astype(np.uint8).reshape(3, -1)
        packed = np.concatenate([codes, f32_to_bf16(scale).view(np.uint8).reshape(3, -1)], axis=1)
        np.testing.assert_array_equal(bf16_to_f32(N.unpack(packed)), ((q - 8) * scale[:, :, None]).reshape(3, -1))

    def test_rows_are_close(self):
        packed = np.fromfile(self.build(), np.uint8).reshape(-1, N.ROW_BYTES)
        self.assertEqual(len(packed), 2 * ROWS)
        want, got = (bf16_to_f32(x).reshape(-1, N.GROUP) for x in (self.table, N.unpack(packed)))
        error, size = (((got - want) ** 2).sum(1)) ** 0.5, ((want ** 2).sum(1)) ** 0.5
        self.assertTrue((error[5 * N.GROUPS : 6 * N.GROUPS] == 0).all())
        relative = error / np.maximum(size, 1e-9)            # of each group, whatever its size
        self.assertLess(relative.mean(), 0.1)
        self.assertLess(relative.max(), 0.25)

    def test_lookup(self):
        """Rows of both parts, some twice, through the model's lookup."""
        path, rows = self.build(), RowReader()
        fd, part = rows.open(path), ROWS * N.ROW_BYTES
        P = {"shards": [np.zeros((ROWS, N.WIDTH), np.uint16)] * 2, "packed": True,
             "tables": [(fd, k * part, N.ROW_BYTES, ROWS) for k in range(2)]}
        m = Qwen4Model.__new__(Qwen4Model)
        m.w = SimpleNamespace(rows=rows)
        ids = np.array([[3, ROWS + 7], [2 * ROWS - 1, 3], [ROWS - 1, ROWS]])
        every = N.unpack(np.fromfile(path, np.uint8).reshape(-1, N.ROW_BYTES))
        np.testing.assert_array_equal(m._ngram_rows(P, ids), every[ids].reshape(3, -1))

    def test_built_once(self):
        path = self.build()
        with mock.patch.object(N, "pack", side_effect=AssertionError("built again")):
            self.build()
        whole = path.read_bytes()
        (self.cache / "meta.json").unlink()          # as after an interrupted build
        path.write_bytes(whole[:100])
        self.build()
        self.assertEqual(path.read_bytes(), whole)

    def test_a_full_disk(self):
        with mock.patch.object(N.shutil, "disk_usage", return_value=SimpleNamespace(free=10**6)):
            with self.assertRaisesRegex(OSError, "needs"):
                self.build()


if __name__ == "__main__":
    unittest.main()
