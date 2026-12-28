"""--gpu-memory-utilization: how much memory the plan may use, that it reaches the model, and limits that are too small. Host
only; tests/test_small_cache.py checks that a real engine stays within its limit."""

import threading
import unittest
from types import SimpleNamespace
from unittest import mock

from qwen4_cutile.engine import engine as E
from qwen4_cutile.engine.memory import kv_room_hints
from qwen4_cutile.model.qwen4 import ExpertStore
from qwen4_cutile.runtime import device as dev

GB = 2**30


class FreeMemoryTest(unittest.TestCase):
    def free(self, limit, free, pool, margin=0):
        """free: on the GPU; pool: what this process holds already."""
        device = SimpleNamespace(memory_resource=SimpleNamespace(attributes=SimpleNamespace(reserved_mem_current=pool)))
        with mock.patch.object(dev, "driver", SimpleNamespace(cuMemGetInfo=lambda: (0, free, 16 * GB))), \
             mock.patch.object(dev, "device", return_value=device):
            return dev.free_memory(margin, limit)

    def test_without_a_limit_all_that_is_free(self):
        self.assertEqual(self.free(None, 13 * GB, 2 * GB), 13 * GB)
        self.assertEqual(self.free(None, 13 * GB, 2 * GB, margin=GB), 12 * GB)

    def test_the_limit_counts_all_memory_of_the_process(self):
        self.assertEqual(self.free(8 * GB, 13 * GB, 2 * GB), 6 * GB - dev.OUTSIDE_POOL)
        self.assertLess(self.free(1 * GB, 13 * GB, 2 * GB), 0)

    def test_other_programs(self):
        """They do not count, unless they leave less than the limit allows."""
        self.assertEqual(self.free(8 * GB, 7 * GB, 2 * GB), 6 * GB - dev.OUTSIDE_POOL)
        self.assertEqual(self.free(8 * GB, 3 * GB, 2 * GB), 3 * GB)

    def test_the_margin_is_part_of_the_free_memory(self):
        """With a limit the others have the rest of the GPU: no margin within the limit."""
        self.assertEqual(self.free(8 * GB, 13 * GB, 2 * GB, margin=GB), 6 * GB - dev.OUTSIDE_POOL)
        self.assertEqual(self.free(8 * GB, 6 * GB, 2 * GB, margin=GB), 5 * GB)


class OptionTest(unittest.TestCase):
    def test_values(self):
        for share in (0, -0.5, 1.01, 50):
            with self.assertRaisesRegex(ValueError, "gpu_memory_utilization"):
                E.Engine(E.EngineConfig("", gpu_memory_utilization=share))

    def test_the_model_gets_the_limit(self):
        class Loaded(Exception):
            pass

        class Model:
            takes_reserve = True

            def __init__(self, *args, **kw):
                raise Loaded(kw["reserve_bytes"], kw["margin_bytes"], kw["limit_bytes"])
        for share, limit in ((None, None), (0.5, 8 * GB), (1.0, 16 * GB)):
            e = E.Engine.__new__(E.Engine)
            e.config, e.model_dir, e.model_cfg = E.EngineConfig("", gpu_memory_utilization=share), "", None
            e.model_cls, e._plan_offload_model = Model, lambda: (3 * GB, 512, GB)
            e._mem_info = lambda: (15 * GB, 16 * GB)
            with mock.patch.object(E.dev, "init"), mock.patch.dict(E.os.environ, {"SERVE_GPU_MARGIN_GB": "0.25"}), \
                 self.assertRaises(Loaded) as cm:
                e._init_gpu()
            self.assertEqual(cm.exception.args, (3 * GB, GB // 4, limit))

    def test_the_error_ends_with_the_reason(self):
        e = E.Engine.__new__(E.Engine)
        e._ready, e._init_error = threading.Event(), MemoryError("1.1 GB more")
        e._run = e._ready.set
        with self.assertRaisesRegex(RuntimeError, "failed to start: 1.1 GB more$"):
            e.start()

    def test_no_hint_at_the_option_when_all_memory_is_used(self):
        c = SimpleNamespace(gpu_memory_utilization=None, kv_cache_dtype="fp8", max_num_seqs=2, prefix_cache_slots=1)
        self.assertEqual(kv_room_hints(c), ["a smaller model"])


class SlotsTest(unittest.TestCase):
    def test_enough_for_any_step(self):
        st = ExpertStore.__new__(ExpertStore)
        st.main_layers, st.bytes_per_expert = 40, 1_000_000
        own = 2 * 40 * ExpertStore.SPARE + 2 * ExpertStore.MAX_ADMIT
        for shared, work in ((0, 0), (512, 430)):
            least = own + shared + work
            self.assertEqual(st.slots_in(least * 1_000_000, shared, work), least)
            self.assertEqual(st.slots_in(least * 1_000_000 + 1_999_999, shared, work), least + 1)
            with self.assertRaisesRegex(MemoryError, f"holds {least - 1} of them, and at least {least}"):
                st.slots_in(least * 1_000_000 - 1, shared, work)
        with self.assertRaisesRegex(MemoryError, rf"holds 0 of them.* {(least * 1_000_000 + 2 * GB) / GB:.1f} GB more"):
            st.slots_in(-2 * GB, 512, 430)

    def test_more_blocks_where_the_cache_is_large_enough(self):
        st, rest = ExpertStore.__new__(ExpertStore), 45_000
        st.main_layers, st.bytes_per_expert = 40, 1_620_000
        for slots, want in ((7600, 2048), (6900, 2048), (2851, 855), (1700, 512), (1518, 512)):
            room = slots * st.bytes_per_expert + 1000
            n, shared = st.share(room, 512, 430, 2048, rest)
            self.assertEqual(shared, want)
            self.assertLessEqual(n * st.bytes_per_expert + (shared - 512) * rest, room)
            self.assertLess(slots - n, 44)
        room = 7600 * st.bytes_per_expert
        self.assertEqual(st.share(room, 512, 430), (7600, 512))                     # (as many as were asked for)
        self.assertEqual(st.share(room, 4096, 430, 2048, rest), (7600, 4096))       # a context of 262,144 tokens
        for work in (430, 860, 1720):       # there is always enough left for any step
            for slots in range(st._least(512, work), 4000, 7):
                n, shared = st.share(slots * st.bytes_per_expert, 512, work, 2048, rest)
                self.assertGreaterEqual(shared, 512)
                self.assertGreaterEqual(n, st._least(shared, work))


if __name__ == "__main__":
    unittest.main()
