"""Deterministic checks. No host load, cgroup writes or CUDA required."""

import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch

from hisearch.retrieval.shell.daemon import SearchCoordinator, _SearchValue
from hisearch.retrieval.shell.engine import ShardedSearchEngine
from hisearch.retrieval.shell.limits import _apply, settings
from hisearch.retrieval.shell.local_runtime import device, validate
from hisearch.retrieval.shell.pressure import PressureGuard, Sample, Unavailable
from hisearch.retrieval.shell.restricted import JAIL


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.t = 10.0
        self.sampler = Mock(return_value=Sample(2, 0, 0))
        self.guard = PressureGuard(1, 0, clock=lambda: self.t, sampler=self.sampler)

    def advance(self, count):
        for _ in range(count):
            self.t += 0.2
            self.guard.tick()

    def test_needs_consecutive_samples_and_quiet_period(self):
        self.sampler.return_value = Sample(1, 0, 0.8)
        self.advance(1)
        self.guard.check()
        self.advance(1)
        with self.assertRaisesRegex(Unavailable, "iowait"):
            self.guard.check()
        self.sampler.return_value = Sample(20, 1, 0.08)
        self.advance(24)
        self.sampler.return_value = Sample(49, 0, 0)
        self.advance(1)
        self.sampler.return_value = Sample(20, 1, 0.08)
        self.advance(24)
        with self.assertRaises(Unavailable):
            self.guard.check()
        self.advance(4)
        self.guard.check()
        with self.assertRaisesRegex(Unavailable, "circuit_changed"):
            self.guard.check(0)

    def test_reader_failure_and_stale_before_monitor_returns(self):
        self.sampler.side_effect = OSError("proc unavailable")
        self.guard.tick()
        with self.assertRaisesRegex(Unavailable, "monitor_error"):
            self.guard.check()
        self.sampler.side_effect = None
        self.advance(30)
        self.t += 1.01
        with self.assertRaisesRegex(Unavailable, "monitor_stale"):
            with self.guard.request(False):
                self.fail()

    def test_no_reopen_while_worker_stuck(self):
        with self.guard.request(True) as epoch, self.guard.running_cpu(epoch):
            self.advance(43)
            with self.assertRaisesRegex(Unavailable, "cpu_stalled"):
                self.guard.check()
        self.advance(28)
        self.guard.check()
        self.assertEqual(self.guard.snapshot()["pending"], 0)

    def test_healthy_completions_reset_stall_timer(self):
        for _ in range(10):
            with self.guard.request(True) as epoch, self.guard.running_cpu(epoch):
                self.advance(6)
                self.guard.check()

    @patch.dict(os.environ, {JAIL: "/unused"})
    def test_queue_cap_also_applies_to_gpu_suffix_and_cache_followers(self):
        engine = Mock(timeout=1, n_shards=1)
        engine.gpu_index.search.return_value = ("row\n", 0)
        service = SearchCoordinator(
            engine,
            threading.BoundedSemaphore(1),
            cpu_max_inflight=1,
            guard=self.guard,
            result_cache_bytes=10240,
            first_stage_cache_bytes=0,
            first_stage_max_entry_bytes=0,
        )
        service._execute_uncached = Mock(
            return_value=(_SearchValue("ok", 0, "fallback"), True)
        )
        gpu = "rg -F apple corpus.jsonl | head -1"
        cpu = "rg -A1 apple corpus.jsonl | head -2"
        with self.guard.request(True):
            for cmd in (cpu, gpu + " | wc -l", "rg apple corpus.jsonl"):
                value, _ = service.execute(cmd, None, None)
                self.assertEqual(
                    (value.returncode, value.fallback_reason), (-3, "cpu_queue_full")
                )
            self.assertEqual(service.execute(gpu, None, None)[0].stdout, "row\n")
        self.assertEqual(service.execute(cpu, None, None)[0].stdout, "ok")
        self.sampler.return_value = Sample(1, 16, 0)
        self.advance(1)
        for cmd in (gpu, cpu):
            self.assertEqual(service.execute(cmd, None, None)[0].returncode, -3)
        self.assertEqual(
            self.guard.snapshot()["rejected"], {"cpu_queue_full": 3, "blocked": 2}
        )

    def test_telemetry_cannot_block_search_or_grow_unbounded(self):
        engine = ShardedSearchEngine.__new__(ShardedSearchEngine)
        engine._log_path = "/unused"
        engine._n_shards = 1
        started, release = threading.Event(), threading.Event()

        def blocked(*_args, **_kwargs):
            started.set()
            release.wait(3)
            raise OSError("read-only")

        with (
            patch("hisearch.retrieval.shell.engine.open", blocked),
            engine.buffered_log(),
        ):
            try:
                engine._log("a", "head", 0, "", 0)
                self.assertTrue(started.wait(1))
                start = time.monotonic()
                for _ in range(1024):
                    engine._log("b", "head", 0, "", 0)
                self.assertLess(time.monotonic() - start, 1)
                self.assertEqual(engine._log_queue.qsize(), 512)
            finally:
                release.set()

    def test_no_missing_controller_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "memory.max"
            with self.assertRaisesRegex(RuntimeError, "missing cgroup"):
                _apply(file, "1024")
            self.assertFalse(file.exists())
        self.assertEqual(
            settings(True, "8:0", 2, 1024, 128, 32)[""]["io.max"], "8:0 rbps=33554432"
        )
        self.assertEqual(
            settings(False, "8:0", 2, 1024, 128, 32)["cpu"]["cpu.cfs_quota_us"],
            "200000",
        )
        with self.assertRaises(ValueError):
            settings(False, "8:0", 0, 0, 0, 0)

    def test_reject_unverified_mount_and_noncanonical_paths(self):
        with self.assertRaises(ValueError):
            device("/proc")
        with tempfile.TemporaryDirectory() as root:
            link = Path(root) / "link"
            link.symlink_to("/proc")
            with self.assertRaises(ValueError):
                device(link)
            with self.assertRaises(ValueError):
                validate(Path(root) / "jail", link, "/tmp")
