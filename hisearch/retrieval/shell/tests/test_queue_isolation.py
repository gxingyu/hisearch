"""Admission tests independent of CUDA availability."""

import os
import signal
import socket
import tempfile
from contextlib import ExitStack
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock, patch

from hisearch.retrieval.shell.client import DaemonClient
from hisearch.retrieval.shell.daemon import (
    SearchCoordinator,
    _SearchValue,
    recv_msg,
    send_msg,
    serve,
)
from hisearch.retrieval.shell.restricted import JAIL

GPU = "rg -F apple corpus.jsonl | head -n 2"
CPU = "rg -A1 apple corpus.jsonl | head -n 2"
MIXED = GPU + " | wc -l"


class IsolationTests(unittest.TestCase):
    def setUp(self):
        jail = patch.dict(os.environ, {JAIL: "/unused"})
        jail.start()
        self.addCleanup(jail.stop)
        self.engine = Mock(timeout=3, n_shards=1)
        self.engine.gpu_index.search.return_value = ("apple\n", 0)
        self.service = SearchCoordinator(
            self.engine,
            threading.BoundedSemaphore(1),
            cpu_max_inflight=1,
            result_cache_bytes=1024 * 1024,
            first_stage_cache_bytes=0,
            first_stage_max_entry_bytes=0,
        )
        self.cpu = Mock(return_value=(_SearchValue("cpu\n", 0, "head"), True))
        self.service._execute_uncached = self.cpu

    def call(self, cmd, timeout=1):
        return self.service.execute(
            cmd, None, None, deadline=time.monotonic() + timeout
        )

    def test_gpu_progress_when_cpu_full_and_reverse(self):
        with self.service.cpu_slots:
            v, stats = self.call(GPU)
            self.assertEqual(
                (v.stdout, stats.gpu_index, stats.cpu_queue_s), ("apple\n", True, 0)
            )
            v, stats = self.call(CPU, 0.03)
            self.assertEqual(v.returncode, -1)
            self.assertGreater(stats.cpu_queue_s, 0.01)
            self.assertEqual(stats.gpu_queue_s, 0)
            self.cpu.assert_not_called()
        with self.service.query_slots:
            v, stats = self.call(CPU)
            self.assertEqual(
                (v.stdout, stats.cache_status, stats.gpu_queue_s), ("cpu\n", "miss", 0)
            )
            v, stats = self.call(GPU)
            self.assertEqual(
                (v.returncode, stats.cache_status, stats.gpu_queue_s), (0, "hit", 0)
            )
            v, stats = self.call(GPU.replace("apple", "pear"), 0.03)
            self.assertEqual(v.returncode, -1)
            self.assertGreater(stats.gpu_queue_s, 0.01)

    def test_prefix_waits_without_holding_gpu(self):
        done = threading.Event()

        def search(query, deadline):
            done.set()
            return "apple\n", 0

        self.engine.gpu_index.search.side_effect = search
        with patch(
            "hisearch.retrieval.shell.daemon.run_stages_on_text",
            return_value=("1\n", 0),
        ) as suffix:
            with ThreadPoolExecutor(1) as pool:
                with self.service.cpu_slots:
                    work = pool.submit(self.call, MIXED)
                    self.assertTrue(done.wait(1))
                    value, _ = self.call(GPU, 0.3)
                    self.assertEqual(value.stdout, "apple\n")
                    self.assertFalse(work.done())
                    suffix.assert_not_called()
                value, stats = work.result(timeout=2)
            self.assertEqual((value.stdout, stats.strategy), ("1\n", "gpu_prefix"))
            self.assertGreater(stats.cpu_queue_s, 0)
            suffix.assert_called_once()

    def test_expired_suffix_and_overflow_cannot_bypass_cpu_limit(self):
        with (
            self.service.cpu_slots,
            patch("hisearch.retrieval.shell.daemon.run_stages_on_text") as suffix,
        ):
            v, stats = self.call(MIXED, 0.03)
            self.assertEqual(v.returncode, -1)
            self.assertGreater(stats.cpu_queue_s, 0.01)
            suffix.assert_not_called()
            self.engine.gpu_index.search.return_value = ("row\n" * 128, 0)
            v, stats = self.call("rg row corpus.jsonl", 0.03)
            self.assertEqual(v.returncode, -1)
            self.assertGreater(stats.cpu_queue_s, 0.01)
            self.cpu.assert_not_called()

    def test_errors_release_slots_and_are_not_cached(self):
        self.engine.gpu_index.search.side_effect = [RuntimeError("test"), ("ok", 0)]
        with self.assertRaises(RuntimeError):
            self.call(GPU)
        self.assertEqual(self.call(GPU)[0].stdout, "ok")
        self.cpu.side_effect = [
            RuntimeError("test"),
            (_SearchValue("ok", 0, "head"), True),
        ]
        with self.assertRaises(RuntimeError):
            self.call(CPU)
        self.assertEqual(self.call(CPU)[0].stdout, "ok")

    def test_only_bounded_gpu_searches_get_reserved_ingress(self):
        client = DaemonClient.__new__(DaemonClient)
        client.split_queues = True
        self.assertTrue(client.uses_gpu_queue(GPU))
        self.assertTrue(client.uses_gpu_queue("rg -F word corpus.jsonl | wc -l"))
        for cmd in (
            CPU,
            MIXED,
            "rg word corpus.jsonl",
            "rg x corpus.jsonl | rg y / | head -1",
        ):
            self.assertFalse(client.uses_gpu_queue(cmd))
        client.split_queues = False
        self.assertFalse(client.uses_gpu_queue(GPU))

    def test_cpu_connections_cannot_fill_gpu_listener(self):
        hooks = {}
        ready = threading.Event()

        def register(sig, handler):
            hooks[sig] = handler
            if sig == signal.SIGINT:
                ready.set()

        with (
            tempfile.TemporaryDirectory() as root,
            patch(
                "hisearch.retrieval.shell.daemon.signal.signal", side_effect=register
            ),
            ThreadPoolExecutor(1) as pool,
        ):
            path = os.path.join(root, "test.sock")
            process = pool.submit(serve, path, self.engine, cpu_max_inflight=1)
            self.assertTrue(ready.wait(3))
            try:
                client = DaemonClient(path, timeout=2)
                self.assertTrue(client.split_queues)
                with ExitStack() as stack:
                    # Fill the 32 CPU connection handlers without starting
                    # any subprocesses. Ensure every connection was accepted.
                    for _ in range(32):
                        conn = stack.enter_context(socket.socket(socket.AF_UNIX))
                        conn.settimeout(2)
                        conn.connect(path + ".cpu")
                        send_msg(conn, {"op": "queues"})
                        self.assertTrue(recv_msg(conn)["split"])
                    self.assertEqual(client.execute(GPU), ("apple\n", 0))
                    self.assertTrue(client.last_stats.gpu_index)
                    self.assertEqual(client.last_stats.cpu_queue_s, 0)
                    self.assertEqual(client.execute(GPU), ("apple\n", 0))
                    self.assertEqual(client.last_stats.cache_status, "hit")
                # The invalid command takes the ordinary ingress. Release its handlers first.
                self.assertEqual(
                    client.execute("rg x corpus.jsonl | rg y / | head -1"), ("", -2)
                )
            finally:
                hooks[signal.SIGTERM](signal.SIGTERM, None)
                process.result(timeout=5)
            self.assertFalse(os.path.exists(path))
            self.assertFalse(os.path.exists(path + ".cpu"))
