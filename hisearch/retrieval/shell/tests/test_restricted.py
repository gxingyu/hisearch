import json
import os
import shutil
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from hisearch.retrieval.shell import restricted as r
from hisearch.retrieval.shell.engine import ShardedSearchEngine
from hisearch.retrieval.shell.daemon import SearchCoordinator
from hisearch.retrieval.shell.subprocesses import run_pipeline


class GrammarTests(unittest.TestCase):
    def test_paths_and_executable_stages_are_not_operands(self):
        for bad in (
            'rg -F word corpus.jsonl | rg -i -F "2020" / devnull',
            "rg -F word corpus.jsonl | grep name other",
            "rg word other corpus.jsonl",
            "rg word ../corpus.jsonl",
            "rg --files corpus.jsonl",
            "rg --file=x corpus.jsonl",
            "rg -- word corpus.jsonl | head -n 2 data",
            "cat corpus.jsonl | cat corpus.jsonl",
            "rg word corpus.jsonl | wc -l file",
            "rg word corpus.jsonl | sort",
            "/bin/rg word corpus.jsonl",
            "rg word corpus.jsonl | sed 1p",
            "rg word corpus.jsonl | cut -f 3 other",
            "rg word corpus.jsonl | rg -e text other",
            "rg -e text corpus.jsonl | tail -n 1000000",
            "rg word corpus.jsonl || cat",
        ):
            with self.subTest(cmd=bad), self.assertRaises(ValueError):
                r.compile_pipeline(bad)

    def test_path_like_literals_remain_literals(self):
        _, args = r.compile_pipeline(
            'rg -F "A/B | C" corpus.jsonl | grep -F -- "-f" | head -n 3'
        )
        self.assertIn("A/B | C", args[0])
        self.assertEqual(args[1], ["grep", "-F", "-e", "-f", "--", "-"])


@unittest.skipUnless(
    os.geteuid() == 0 and shutil.which("rg"),
    "requires local chroot runtime",
)
class SandboxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        root = Path(temp.name)
        cls.jail = root / "jail"
        r.build_runtime(cls.jail, rg_path=shutil.which("rg"))
        env = patch.dict(os.environ, {r.JAIL: str(cls.jail)})
        env.start()
        cls.addClassCleanup(env.stop)
        corpus = root / "corpus"
        shards = corpus / ".hisearch_shards_32"
        shards.mkdir(parents=True)
        names = [f"shard_{i:02d}" for i in range(32)]
        (shards / "manifest.json").write_text(
            json.dumps(dict(n_shards=32, shards=names))
        )
        for i, name in enumerate(names):
            (shards / name).write_text(f"alpha test{i}\nbeta\n")
        cls.file = corpus / "wiki_corpus.jsonl"
        cls.file.write_bytes(b"".join((shards / name).read_bytes() for name in names))
        cls.engine = ShardedSearchEngine(
            shard_dir=str(shards),
            fallback_corpus_file=str(cls.file),
            timeout=5,
            shard_workers=1,
        )
        cls.service = SearchCoordinator(
            cls.engine,
            threading.BoundedSemaphore(2),
            result_cache_bytes=1 << 20,
            first_stage_cache_bytes=1 << 20,
            first_stage_max_entry_bytes=1 << 19,
        )

    def test_uid_capabilities_root_and_fds(self):
        with subprocess.Popen(
            r.sandbox_command(self.jail, ["cat"]),
            env=r.ENV,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as p:
            try:
                proc = Path(f"/proc/{p.pid}")
                for _ in range(200):
                    if (proc / "root").resolve() == self.jail and (
                        proc / "comm"
                    ).read_text().strip() == "cat":
                        break
                    time.sleep(0.01)
                self.assertEqual((proc / "root").resolve(), self.jail)
                info = (proc / "status").read_text().splitlines()
                self.assertEqual(
                    next(x for x in info if x.startswith("Uid:")).split()[1:],
                    ["65534"] * 4,
                )
                self.assertEqual(
                    int(
                        next(x for x in info if x.startswith("CapEff:")).split()[1], 16
                    ),
                    0,
                )
                self.assertEqual(
                    {x.name for x in (proc / "fd").iterdir()}, {"0", "1", "2"}
                )
            finally:
                p.communicate(b"")
        outside = self.jail.parent / "sentinel"
        outside.write_text("synthetic")
        res = subprocess.run(
            r.sandbox_command(self.jail, ["cat", str(outside)]),
            capture_output=True,
            env=r.ENV,
        )
        self.assertNotEqual(res.returncode, 0)
        self.assertFalse(res.stdout)

    def test_refusal_precedes_cache_or_process(self):
        cmd = "rg alpha wiki_corpus.jsonl | rg test temporary_dir | head -n 2"
        with (
            patch.object(self.engine, "indexed_file_key", side_effect=AssertionError),
            patch("subprocess.Popen", side_effect=AssertionError),
        ):
            result, stats = self.service.execute(cmd, None, None)
            self.assertEqual((result.returncode, stats.strategy), (-2, "rejected"))
            with self.assertRaises(ValueError):
                self.engine.execute(cmd)
            with self.assertRaises(ValueError):
                run_pipeline("rg text other", input=b"hello", timeout=1)

    def test_valid_sharded_cached_downstream_and_fallback(self):
        for command, expected in [
            (
                "rg -iF alpha wiki_corpus.jsonl | head -n 2",
                "alpha test0\nalpha test1\n",
            ),
            (
                "rg -F alpha wiki_corpus.jsonl | grep -F test2 | head -n 1",
                "alpha test2\n",
            ),
            (
                "rg -F alpha wiki_corpus.jsonl | grep -F test1 | head -n 1",
                "alpha test1\n",
            ),
            ("rg -n beta wiki_corpus.jsonl | head -n 1", "2:beta\n"),
            ("cat wiki_corpus.jsonl | wc -l", "64\n"),
        ]:
            with self.subTest(command=command):
                for i in range(2):
                    result, stats = self.service.execute(
                        command, None, {"PATH": "/empty"}
                    )
                    self.assertEqual((result.stdout, result.returncode), (expected, 0))
                    if i:
                        self.assertEqual(stats.cache_status, "hit")
        with self.assertRaises(subprocess.TimeoutExpired):
            run_pipeline("cat wiki_corpus.jsonl", timeout=0)

    def test_gpu_dispatch_and_isolated_suffix(self):
        with patch.object(self.engine, "gpu_index") as gpu:
            invalid, stats = self.service.execute(
                "rg beta corpus.jsonl | rg word / | head -2", None, None
            )
            self.assertEqual((invalid.returncode, stats.strategy), (-2, "rejected"))
            gpu.search.assert_not_called()
            gpu.search.return_value = ("alpha test0\nalpha test1\n", 0)
            command = "rg alpha corpus.jsonl | head -2 | grep -F test1"
            result, stats = self.service.execute(command, None, None)
            self.assertEqual((result.stdout, result.returncode), ("alpha test1\n", 0))
            self.assertTrue(stats.gpu_index)
            self.assertEqual(stats.strategy, "gpu_prefix")
            _, stats = self.service.execute(command, None, None)
            self.assertFalse(stats.gpu_index)
            self.assertEqual(stats.cache_status, "hit")
            gpu.search.assert_called_once()

    def test_gpu_incomplete_prefix_and_timeout(self):
        from hisearch.retrieval.shell.subprocesses import OUTPUT_TRUNCATION_MARKER

        with patch.object(self.engine, "gpu_index") as gpu:
            gpu.search.return_value = ("alpha" + OUTPUT_TRUNCATION_MARKER, 0)
            result, stats = self.service.execute(
                "rg beta corpus.jsonl | head -3 | wc -l", None, None
            )
            self.assertEqual(result.stdout, "3\n")
            self.assertFalse(stats.gpu_index)
            gpu.search.return_value = ("partial\n" * 128, 0)
            result, stats = self.service.execute("rg beta corpus.jsonl", None, None)
            self.assertEqual(result.stdout, "beta\n" * 32)
            self.assertFalse(stats.gpu_index)
            gpu.search.return_value = ("", -1)
            command = "rg never corpus.jsonl | head -1"
            result, _ = self.service.execute(command, None, None)
            self.assertEqual(result.returncode, -1)
            gpu.search.return_value = ("", 0)
            result, stats = self.service.execute(command, None, None)
            self.assertEqual((stats.cache_status, result.returncode), ("miss", 0))

    def test_symlink_is_not_followed(self):
        self.file.rename(self.file.with_suffix(".copy"))
        try:
            self.file.symlink_to(self.file.with_suffix(".copy"))
            with self.assertRaises(OSError):
                run_pipeline("head -n 1 corpus.jsonl", timeout=2)
        finally:
            self.file.unlink()
            self.file.with_suffix(".copy").rename(self.file)
