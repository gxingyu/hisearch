"""Bounded shard fan-out, daemon admission and deadline regression tests."""

import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from hisearch.retrieval.shell.daemon import SearchCoordinator
from hisearch.retrieval.shell.engine import ShardedSearchEngine
from hisearch.retrieval.shell.runners import _run_parallel, run_first_stage_bounded
from hisearch.retrieval.shell.sharder import build_shards


class SearchLimitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        corpus = root / "wiki_corpus.jsonl"
        corpus.write_text("apple pear\napple grape\n" * 100)
        build_shards(str(corpus), str(root / "shards"), n=8)
        cls.engine = ShardedSearchEngine(
            shard_dir=str(root / "shards"), fallback_corpus_file=str(corpus), shard_workers=2
        )

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def coordinator(self, prefix=1 << 20):
        return SearchCoordinator(
            self.engine,
            threading.BoundedSemaphore(1),
            result_cache_bytes=1 << 20,
            first_stage_cache_bytes=prefix,
            first_stage_max_entry_bytes=1 << 20,
        )

    def test_backpressure_and_ordered_early_stop(self):
        lock = threading.Lock()
        calls = []
        active = peak = 0

        def run(cmd, timeout, env):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
                calls.append(cmd)
            time.sleep(0.02 if cmd == "0" else 0.001)
            with lock:
                active -= 1
            return cmd + "\n", "", 0

        with patch("hisearch.retrieval.shell.runners._run_one", side_effect=run):
            parts = _run_parallel(list(map(str, range(32))), 5, None, 2, head_n=2)
        self.assertEqual([row[0] for row in parts], ["0\n", "1\n"])
        self.assertLessEqual(peak, 2)
        self.assertLessEqual(len(calls), 3)

    def test_expired_request_neither_executes_nor_poisons_cache(self):
        coordinator = self.coordinator()
        cmd = "rg apple corpus.jsonl | head -n 1"
        with patch.object(self.engine, "execute") as run:
            result, _ = coordinator.execute(cmd, None, None, deadline=time.monotonic() - 1)
            run.assert_not_called()
        self.assertEqual(result.returncode, -1)
        value, stats = coordinator.execute(cmd, None, None)
        self.assertEqual((value.stdout, stats.cache_status), ("apple pear\n", "miss"))

    def test_prefix_hit_still_obeys_query_limit(self):
        coordinator = self.coordinator()
        coordinator.execute("rg apple corpus.jsonl | rg pear | head -n 1", None, None)
        with coordinator.query_slots, ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                coordinator.execute,
                "rg apple corpus.jsonl | rg grape | head -n 1",
                None,
                None,
                time.monotonic() + 0.05,
            )
            result, stats = future.result(timeout=1)
        self.assertEqual(result.returncode, -1)
        self.assertGreater(stats.queue_s, 0.01)

    def test_prefix_overflow_stops_scanning_and_accounts_for_keys(self):
        stage = self.engine.classify_command("rg apple corpus.jsonl")[1].stages[0]
        with patch("hisearch.retrieval.shell.runners._run_one_bounded", return_value=(b"", 0, True)) as scan:
            result = run_first_stage_bounded(
                stage,
                shard_files=self.engine.shard_files,
                corpus_token="corpus.jsonl",
                timeout=5,
                env=None,
                max_bytes=256,
                workers=2,
            )
        self.assertTrue(result.overflow)
        self.assertLessEqual(scan.call_count, 2)
        coordinator = self.coordinator(64)
        coordinator.execute("rg apple corpus.jsonl | rg grape | head -n 1", None, None)
        self.assertEqual(coordinator.first_stage_cache.info()["entries"], 0)

    def test_partial_timeout_not_returned_or_cached(self):
        coordinator = self.coordinator()
        cmd = "rg apple corpus.jsonl | wc -l"
        with patch("hisearch.retrieval.shell.runners._run_one", return_value=("", "", -1)):
            result, _ = coordinator.execute(cmd, None, None)
        self.assertEqual(result.returncode, -1)
        self.assertEqual(coordinator.execute(cmd, None, None)[0].stdout, "200\n")

    def test_fallback_handles_both_corpus_names(self):
        for token in ("wiki_corpus.jsonl", "corpus.jsonl"):
            self.assertEqual(self.engine.execute(f"cat {token} | head -n 1"), ("apple pear\n", 0))

    def test_empty_stdin_only_for_missing_corpus(self):
        root = Path(self.directory.name)
        engine = ShardedSearchEngine(
            shard_dir=str(root / "shards"), fallback_corpus_file=str(root / "wiki_corpus.jsonl"),
            empty_stdin_without_corpus=True,
        )
        rg = "rg --mmap --no-config -F apple"
        self.assertEqual(engine.execute(rg), ("", 1))
        self.assertEqual(engine.execute(rg + " | head -n 2"), ("", 0))
        self.assertEqual(engine.execute(rg + " | wc -l"), ("0\n", 0))
        for token in ("corpus.jsonl", "wiki_corpus.jsonl"):
            self.assertEqual(engine.execute(f"{rg} {token} | head -n 1"), ("apple pear\n", 0))

    def test_extra_file_operands_do_not_expose_shard_paths(self):
        cmd = 'rg --mmap --no-config -F "apple" "missing" wiki_corpus.jsonl | head -n 1'
        self.assertEqual(self.engine.execute(cmd), ("wiki_corpus.jsonl:apple pear\n", 0))
        self.assertEqual(self.engine.last_stats.strategy, "fallback")

    def test_disabled_prefix_does_not_scan_twice(self):
        with patch("hisearch.retrieval.shell.daemon.run_first_stage_bounded") as scan:
            result, _ = self.coordinator(0).execute(
                "rg apple corpus.jsonl | rg grape | head -n 1", None, None
            )
        scan.assert_not_called()
        self.assertEqual(result.stdout, "apple grape\n")
