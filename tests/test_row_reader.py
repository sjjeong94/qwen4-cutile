import json
import os
import struct
import tempfile
import unittest

import numpy as np

from qwen4_cutile.model.qwen4 import RowReader
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir


class RowReaderTest(unittest.TestCase):
    def test_rows_match_memmap(self):
        """pread rows (serial and threaded) == the memmapped tensor's rows, in a file with two tables."""
        rng = np.random.default_rng(0)
        a = rng.integers(0, 2**16, (500, 24), dtype=np.uint16)
        b = rng.integers(0, 2**16, (300, 24), dtype=np.uint16)
        with tempfile.TemporaryDirectory() as d:
            header = {"a": {"dtype": "BF16", "shape": list(a.shape), "data_offsets": [0, a.nbytes]},
                      "b": {"dtype": "BF16", "shape": list(b.shape), "data_offsets": [a.nbytes, a.nbytes + b.nbytes]}}
            h = json.dumps(header).encode()
            with open(os.path.join(d, "m.safetensors"), "wb") as f:
                f.write(struct.pack("<Q", len(h)) + h + a.tobytes() + b.tobytes())
            st = SafetensorsDir(d)
            for threads, n in ((1, 10), (4, 10), (4, 200)):
                r = RowReader(threads)
                ta, tb = r.table(st, "a"), r.table(st, "b")
                ra, rb = rng.integers(0, 500, n), rng.integers(0, 300, n)
                out = np.zeros((2 * n, 48), np.uint8)
                r.read([(ta, ra, np.arange(n)), (tb, rb, np.arange(n, 2 * n))], out)
                np.testing.assert_array_equal(out.view(np.uint16), np.concatenate([a[ra], b[rb]]))


if __name__ == "__main__":
    unittest.main()
