"""Compare the accelerator against actual bash/rg on the original file."""

import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from hisearch.retrieval.shell.daemon import SearchCoordinator
from hisearch.retrieval.shell.engine import ShardedSearchEngine
from hisearch.retrieval.shell.literal_index import LiteralIndex
from hisearch.retrieval.shell.sharder import build_shards
from hisearch.retrieval.shell.subprocesses import bound_output

RG = "rg --mmap --no-config"


@unittest.skipUnless(shutil.which("cc") and shutil.which("rg"), "needs cc and rg")
class LiteralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.corpus = cls.root / "wiki_corpus.jsonl"
        # Cross multiple 8 KiB blocks, 64-block stripes and shard boundaries.
        rnd = random.Random(1024)
        with cls.corpus.open("w") as stream:
            for i in range(7000):
                words = rnd.choices(["RED", "RED", "lilac", "daisy", "camel", "blue"], k=15)
                special = 'A|B [X] a@b "New" \\ alpha' if i in (998, 3200, 6807) else ""
                stream.write(f"{i} {special} {' '.join(words)} {'x' * (110 + i % 71)}\n")
        build_shards(str(cls.corpus), str(cls.root / "shards"), n=3)
        cls.engine = ShardedSearchEngine(
            shard_dir=str(cls.root / "shards"), fallback_corpus_file=str(cls.corpus), shard_workers=2
        )
        cls.engine.build_literal_index(8 << 20)
        assert cls.engine.literal_index is not None

    @classmethod
    def tearDownClass(cls):
        cls.engine.literal_index = None
        cls.directory.cleanup()

    def check_index(self, cmd):
        expected = subprocess.run(
            cmd,
            cwd=self.root,
            shell=True,
            executable="/bin/bash",
            stdout=subprocess.PIPE,
            timeout=10,
            check=True,
        )
        token, plan = self.engine.classify_command(cmd)
        self.assertEqual(
            self.engine.literal_index.search(plan, token, 10),
            (bound_output(expected.stdout.decode()), 0),
            cmd,
        )

    def test_exact_lines_in_order_and_mixed_case(self):
        for pattern in (
            '-F "x"',
            '-iF "RED"',
            '-F "red"',
            '-F "998 "',
            '-i "LILAC"',
            '-F "A|B"',
            '-iF "[X]"',
            '-iF "{X}"',
            '-F "6999 "',
            r'-F "\"New\""',
            r'-F "\\"',
            "-F 'a@b'",
            "-iF 'a`b'",
            '-F "missing"',
        ):
            self.check_index(f"{RG} {pattern} wiki_corpus.jsonl | head -n 5")
        self.check_index(f'{RG} -F "alpha" wiki_corpus.jsonl | {RG} -iF "RED" | head -3')
        self.check_index(f'cat wiki_corpus.jsonl | {RG} -iF "Alpha" | {RG} -F "New" | head -3')
        with patch.dict(os.environ, HISEARCH_TOOL_MAX_OUTPUT_BYTES="100"):
            self.check_index(f"{RG} -F RED wiki_corpus.jsonl | head -n 8")

    def test_count_and_partial_index_match_real_pipelines(self):
        for term in ('-F "RED"', '-iF "red"', '-F "alpha"', '-F "absent"'):
            self.check_index(f"{RG} {term} wiki_corpus.jsonl | wc -l")
            self.check_index(f"{RG} {term} wiki_corpus.jsonl | grep -F blue | wc -l")
        coordinator = SearchCoordinator(
            self.engine, threading.BoundedSemaphore(1), result_cache_bytes=0,
            first_stage_cache_bytes=1 << 20, first_stage_max_entry_bytes=1 << 20,
        )
        cmd = f'{RG} -F alpha wiki_corpus.jsonl | grep -E "RED|blue" | head -n 3'
        ref = subprocess.check_output(cmd, cwd=self.root, shell=True)
        with patch("hisearch.retrieval.shell.daemon.run_first_stage_bounded") as scan:
            value, _ = coordinator.execute(cmd, None, None)
            scan.assert_not_called()
        self.assertTrue(ref)
        self.assertEqual((value.stdout.encode(), value.returncode), (ref, 0))

    def test_indexed_prefix_limit_timeout_and_fallback(self):
        def prefix(term, cap, timeout=10):
            token, plan = self.engine.classify_command(
                f'{RG} {term} wiki_corpus.jsonl | grep -E "RED|blue" | head -n 3'
            )
            return self.engine.literal_index.first_stage(
                plan.stages[0], token, time.monotonic() + timeout, cap, self.engine.n_shards,
            )

        self.assertTrue(prefix("-F alpha", 12).overflow)
        self.assertEqual(prefix("-F absent", 1024).returncode, 1)
        self.assertEqual(prefix("-F alpha", 1024, -1).returncode, -1)
        self.assertIsNone(prefix("-F RED", 8 << 20))  # per-shard range buffer filled
        self.assertIsNone(prefix('"a.*b"', 1024))

    def test_missing_extra_filename_preserves_rg_prefix_and_shares_cache(self):
        coordinator = SearchCoordinator(
            self.engine,
            threading.BoundedSemaphore(2),
            result_cache_bytes=1 << 20,
            first_stage_cache_bytes=0,
            first_stage_max_entry_bytes=0,
        )
        for flags, expected_status in [
            ('-F "alpha"', "miss"),
            ('-F "alpha" -F "other1"', "miss"),
            ('-F "alpha" -F "other2"', "hit"),
            ('-i -F "Alpha" -F "some name"', "miss"),
            ('-F "Alpha" "another file" -i "more" -F "missing"', "hit"),
            ('-i "Alpha" "other" -F', "hit"),
            ('-i -w "ALPHA" "absent" "file2"', "miss"),
            ('-Fi "ALPHA" -w "absent2"', "hit"),
            ('-F "alpha" rg -F other3', "hit"),
            ('-F "alpha" "Pratt & Whitney" -F "El Clásico"', "hit"),
            ('-F "red" -i -F "missing"', "miss"),
            ('-F "unmatched" -F "other"', "miss"),
        ]:
            cmd = f"{RG} {flags} wiki_corpus.jsonl | head -n 3"
            reference = subprocess.run(
                cmd, cwd=self.root, shell=True, executable="/bin/bash", capture_output=True, timeout=10
            )
            value, stats = coordinator.execute(cmd, None, None)
            self.assertEqual((value.stdout, value.returncode), (reference.stdout.decode(), reference.returncode))
            self.assertEqual(stats.cache_status, expected_status)
            self.assertEqual(stats.literal_index, expected_status == "miss")

    def test_extra_filename_guard(self):
        for flags in [
            '-F "alpha" -F "wiki_corpus.jsonl"',
            '-F "alpha" -F "shards"',
            '-F "alpha" -F "a/b"',
            '-F "alpha" -F "glob*"',
            '-F "alpha" -e "other"',
            '-F "$HOME" -F "other"',
            '-F "alpha" -F "-e"',
            '-F "alpha" "missing" "shards"',
            '-i "a.*a" "missing"',
            '-F "alpha" "missing" --stats',
            '-i "red" -w "../subdir"',
        ]:
            self.assertIsNone(self.engine.indexed_file_key(f"{RG} {flags} wiki_corpus.jsonl | head -n 3"))
        cmd = f'{RG} -F "alpha" -F "changed" wiki_corpus.jsonl | head -n 3'
        self.assertIsNotNone(self.engine.indexed_file_key(cmd))
        self.assertIsNone(self.engine.indexed_file_key(cmd + " | head -1"))
        path = self.root / "changed"
        path.symlink_to("dangling")
        try:
            self.assertIsNone(self.engine.indexed_file_key(cmd))
        finally:
            path.unlink()

    def test_whole_words_grep_and_trailing_flags(self):
        for stage in (
            f'{RG} -Fw "alph"',
            f'{RG} -w "red" -i',
            f'{RG} -F "alpha" -i',
            f'{RG} -i -w "red blue"',
            f'{RG} -Fw "98"',
            'grep -iw "alpha"',
            'grep -F "RED"',
        ):
            self.check_index(f"{stage} wiki_corpus.jsonl | head -n 5")
        self.check_index(f'{RG} -F "alpha" wiki_corpus.jsonl | grep -wi "RED" | head -n 3')
        self.check_index(f'{RG} -F "alpha" wiki_corpus.jsonl | grep -wi "RE" | head -n 3')

    def test_nonliteral_syntax_is_delegated(self):
        for stage in [
            '-i "x.*y"',
            '-i "x.y"',
            '-F "$HOME"',
            "-F x*",
            '-w -F ".hi"',
            '-F "café"',
            '-F "-n"',
            '-F "x" other',
            '-F "wiki_corpus.jsonl"',
        ]:
            token, plan = self.engine.classify_command(f"{RG} {stage} wiki_corpus.jsonl | head -n 5")
            self.assertIsNone(self.engine.literal_index.search(plan, token, 10), stage)

    def test_no_full_pipeline_and_shared_cached_results(self):
        coordinator = SearchCoordinator(
            self.engine,
            threading.BoundedSemaphore(2),
            result_cache_bytes=1 << 20,
            first_stage_cache_bytes=0,
            first_stage_max_entry_bytes=0,
        )
        cmd = f"{RG} -F alpha wiki_corpus.jsonl | head -n 2"
        with (
            patch.object(self.engine, "execute", side_effect=AssertionError("unexpected process")),
            ThreadPoolExecutor(max_workers=8) as pool,
        ):
            results = list(pool.map(lambda _: coordinator.execute(cmd, None, None), range(32)))
        self.assertEqual(len({value.stdout for value, _ in results}), 1)
        self.assertEqual(sum(stats.literal_index for _, stats in results), 1)
        self.assertEqual(sum(stats.cache_status == "miss" for _, stats in results), 1)

    def test_budget_invalid_corpus_and_deadline(self):
        with self.assertRaises(ValueError):
            LiteralIndex(self.engine.shard_files, 1, 1)
        path = self.root / "invalid"
        for content in [b"missing LF", b"abc\r\n", b"ab\0c\n", "café\n".encode(), b"x" * 20000 + b"\n"]:
            path.write_bytes(content)
            with self.assertRaises(ValueError):
                LiteralIndex([str(path)], 1 << 20, 1)
        token, plan = self.engine.classify_command(f"{RG} -F no-match wiki_corpus.jsonl | head -n 1")
        self.assertEqual(self.engine.literal_index.search(plan, token, -1), ("", -1))

    def test_no_compiler_uses_bounded_fallback(self):
        engine = ShardedSearchEngine(
            shard_dir=str(self.root / "shards"), fallback_corpus_file=str(self.corpus)
        )
        with patch("hisearch.retrieval.shell.literal_index._load_library", side_effect=FileNotFoundError):
            engine.build_literal_index(1 << 20)
        self.assertIsNone(engine.literal_index)
        self.assertEqual(engine.execute(f"{RG} -F missing corpus.jsonl | head -n 3"), ("", 0))
