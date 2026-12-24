"""Set HISEARCH_TEST_GPU_DEVICES=0 or 0,1,... to run native CUDA tests."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import random
import shlex
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from hisearch.retrieval.shell.gpu_index import compile_query, GpuIndex
from hisearch.retrieval.shell.literal_index import LiteralIndex
from hisearch.retrieval.shell.restricted import compile_pipeline, ENV
from hisearch.retrieval.shell.subprocesses import bound_output


def query(command):
    return compile_query(compile_pipeline(command)[1])


class GrammarTests(unittest.TestCase):
    def test_decline_unsupported(self):
        for cmd in (
            "rg -A 2 test corpus.jsonl | head -2",
            "rg -n x corpus.jsonl | grep -F x | head -2",
            "rg -v x corpus.jsonl | head -2",
            "rg -F -e x -e y corpus.jsonl | head -2",
            "rg -F -F x corpus.jsonl | head -2",
            "rg -i 'K' corpus.jsonl | head -2",
            "grep -E 'a|b' corpus.jsonl | head -2",
            "rg -F x corpus.jsonl | head -2 | grep -F x",
            "rg -F x corpus.jsonl | head -129",
            "rg -F x corpus.jsonl | wc -c",
            "rg -F x corpus.jsonl | tail -2",
            "rg 'a.*' corpus.jsonl | head -2",
            "rg -w 'a.*b' corpus.jsonl | head -2",
            "rg '[ab]' corpus.jsonl | head -2",
            "rg 'a|b?' corpus.jsonl | head -2",
            "rg 'a{2}' corpus.jsonl | head -2",
            "rg '" + "a" * 1025 + "' corpus.jsonl | head -2",
            "rg '" + "|".join(["a"] * 17) + "' corpus.jsonl | head -2",
        ):
            self.assertIsNone(query(cmd), cmd)
        with self.assertRaises(ValueError):
            query("rg -F x corpus.jsonl | rg y / | head -2")

    def test_necessary_grams(self):
        self.assertEqual(query("rg 'aaaa|bbbb' corpus.jsonl | head -2").grams, 0)
        self.assertEqual(query("rg 'abcd.efgh' corpus.jsonl | head -2").grams, 2)
        self.assertEqual(query("rg 'abcd.*efgh' corpus.jsonl | head -2").grams, 2)
        self.assertEqual(query("rg -F abcd corpus.jsonl | wc -l").limit, 0)
        self.assertEqual(query("rg -F abcd corpus.jsonl | head -n 8").limit, 8)
        self.assertEqual(query("rg -F abcd corpus.jsonl").limit, 128)


@unittest.skipUnless(
    os.getenv("HISEARCH_TEST_GPU_DEVICES"), "opt-in CUDA integration test"
)
class GpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        devices = list(map(int, os.environ["HISEARCH_TEST_GPU_DEVICES"].split(",")))
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        paths = []
        data = []
        for i in range(max(len(devices), 3)):
            path = cls.root / str(i)
            text = "".join(
                f"{i}:{j} {'Rare' if j % 2711 == 0 else 'none'} a_42 Aether Kid's a|b RED*red redder {'x' * (j % 71)}\n"
                for j in range(12000)
            )
            path.write_text(text)
            data.append(text)
            paths.append(str(path))
        cls.data = "".join(data).encode()
        cls.index = GpuIndex(LiteralIndex(paths, 64 << 20, 2), devices)
        cls.addClassCleanup(cls.index.close)

    def expected(self, command):
        data = self.data
        for argv in compile_pipeline(command)[1]:
            result = subprocess.run(
                argv,
                input=data,
                capture_output=True,
                env={**ENV, "PATH": os.environ["PATH"]},
                timeout=15,
            )
            self.assertIn(result.returncode, (0, 1))
            data = result.stdout
        return bound_output(data.decode()), 0

    def test_equivalence(self):
        for cmd in (
            "rg -iF rare corpus.jsonl | head -n 128",
            "grep -ni rare corpus.jsonl | head -n 128",
            "rg -F " + shlex.quote("Kid's") + " corpus.jsonl | head -n 4",
            "rg -iw red corpus.jsonl | wc -l",
            "rg -w 42 corpus.jsonl | head -n 2",
            "rg -i 'rare.*red.*der' corpus.jsonl | head -n 9",
            "rg '^1:.*Rare.*xx$' corpus.jsonl | wc -l",
            r"rg 'rare|Rare' corpus.jsonl | grep 'none\|redder' | head -4",
            r"rg 'a\|b' corpus.jsonl | head -4",
            "rg 'R.re' corpus.jsonl | grep -F 'RED*red' | wc -l",
            "rg -F 'not found' corpus.jsonl | head -n 2",
            "rg -iF 'café' corpus.jsonl | head -n 3",
            "cat corpus.jsonl | rg -F Rare | head -n 3",
        ):
            with self.subTest(cmd=cmd):
                q = query(cmd)
                self.assertIsNotNone(q)
                self.assertEqual(
                    self.index.search(q, time.monotonic() + 10), self.expected(cmd)
                )

    def test_overlapping_queries(self):
        randomizer = random.Random(421)
        commands = [
            f'rg -F "1:{i} " corpus.jsonl | head -2'
            for i in [randomizer.randrange(12000) for _ in range(80)]
        ]
        commands += [
            "rg -F RED corpus.jsonl | head -n 128",
            "rg -F Rare corpus.jsonl | wc -l",
        ] * 20

        def run(cmd):
            return self.index.search(query(cmd), time.monotonic() + 10)

        with patch.dict(os.environ, HISEARCH_TOOL_MAX_OUTPUT_BYTES="250"):
            with ThreadPoolExecutor(16) as pool:
                results = list(pool.map(run, commands))
            expected = {cmd: self.expected(cmd) for cmd in set(commands)}
            self.assertEqual(results, [expected[cmd] for cmd in commands])
        self.assertEqual(
            self.index.search(query(commands[0]), time.monotonic() - 1), ("", -1)
        )
