"""Exercise rollout worker admission without loading a model."""

import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hisearch.agent.search_corpus_tool import SearchCorpusTool
from hisearch.retrieval.shell.client import DaemonClient
from hisearch.retrieval.shell.engine import EngineStats


class ShellQueueTests(unittest.IsolatedAsyncioTestCase):
    async def test_gpu_runs_while_only_cpu_worker_is_busy(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "wiki_corpus.jsonl").touch()
            engine = DaemonClient.__new__(DaemonClient)
            engine.split_queues = True
            engine._stats = threading.local()
            busy = threading.Event()
            release = threading.Event()

            def execute(command, env):
                gpu = engine.uses_gpu_queue(command)
                if not gpu:
                    busy.set()
                    if not release.wait(5):
                        raise TimeoutError
                engine.last_stats = EngineStats(gpu_index=gpu)
                return "result", 0

            engine.execute = execute
            with (
                patch.dict("os.environ", VERL_TOOL_CORPUS_ROOT=root),
                patch.object(
                    SearchCorpusTool, "_build_search_engine", return_value=engine
                ),
            ):
                tool = SearchCorpusTool({"executor_workers": 1}, None)
            tool.set_tokenizer(lambda *args, **kwargs: {"input_ids": [1]})

            for batched in (False, True):
                busy.clear()
                release.clear()
                agent = SimpleNamespace(batch_corpus_search=batched)

                def call(command):
                    return tool.execute("test", {"command": command}, agent_data=agent)

                slow = asyncio.create_task(call("rg -A1 x corpus.jsonl | head -2"))
                try:
                    self.assertTrue(await asyncio.to_thread(busy.wait, 2))
                    result, _, metrics = await asyncio.wait_for(
                        call("rg -F x corpus.jsonl | head -2"), timeout=2
                    )
                    self.assertEqual(json.loads(result.text)["stdout"], "result")
                    self.assertTrue(metrics["gpu_index"])
                    self.assertFalse(slow.done())
                finally:
                    release.set()
                    response = await slow
                self.assertFalse(response[2]["gpu_index"])

    async def test_protected_burst_sheds_before_executor(self):
        with tempfile.TemporaryDirectory() as root:
            Path(root, "wiki_corpus.jsonl").touch()
            engine = DaemonClient.__new__(DaemonClient)
            engine.split_queues = True
            engine.pressure = {"capacity": 12}
            engine._stats = threading.local()
            started, release = threading.Event(), threading.Event()

            def execute(command, env):
                if not engine.uses_gpu_queue(command):
                    started.set()
                    if not release.wait(10):
                        raise TimeoutError
                engine.last_stats = EngineStats()
                return "ok", 0

            engine.execute = execute
            with (
                patch.dict("os.environ", VERL_TOOL_CORPUS_ROOT=root),
                patch.object(
                    SearchCorpusTool, "_build_search_engine", return_value=engine
                ),
            ):
                tool = SearchCorpusTool({"executor_workers": 4}, None)
            tool.set_tokenizer(lambda *args, **kwargs: {"input_ids": [1]})
            for batched in (False, True):
                release.clear()
                started.clear()
                agent = SimpleNamespace(batch_corpus_search=batched)

                async def request(i):
                    return await tool.execute(
                        "t",
                        {"command": f"rg -A1 x{i} corpus.jsonl | head -2"},
                        agent_data=agent,
                    )

                tasks = [asyncio.create_task(request(i)) for i in range(128)]
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    await asyncio.sleep(0.01)
                    self.assertEqual(sum(t.done() for t in tasks), 116)
                    item = await tool.execute(
                        "t",
                        {"command": "rg -F x corpus.jsonl | head -2"},
                        agent_data=agent,
                    )
                    self.assertEqual(item[2]["exit_code"], 0)
                finally:
                    release.set()
                    results = await asyncio.gather(*tasks)
                self.assertEqual(sum(r[2]["exit_code"] == -3 for r in results), 116)
                self.assertEqual(sum(r[2]["exit_code"] == 0 for r in results), 12)
