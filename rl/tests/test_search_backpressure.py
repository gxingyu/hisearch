"""Worker-side shell admission should never queue a batch in a thread pool."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from grepseek.trainer.verl_integration.tool_executors import run_batched_shell, run_shell


class ShellAdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_running_work_keeps_slot_until_thread_exits(self):
        started, release = threading.Event(), threading.Event()

        def block():
            started.set()
            release.wait(5)

        with (
            ThreadPoolExecutor(max_workers=1) as executor,
            patch.object(executor, "submit", wraps=executor.submit) as submit,
        ):
            first = asyncio.create_task(run_shell(executor, 1, block))
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 2))
                waiting = [asyncio.create_task(run_shell(executor, 1, lambda: "ok")) for _ in range(16)]
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first
                await asyncio.sleep(0)
                self.assertEqual(submit.call_count, 1)
                waiting[0].cancel()
            finally:
                release.set()
            outcomes = await asyncio.gather(*waiting, return_exceptions=True)
            self.assertIsInstance(outcomes[0], asyncio.CancelledError)
            self.assertTrue(all(value == "ok" and delay >= 0 for value, delay in outcomes[1:]))
            self.assertEqual(submit.call_count, 16)

    async def test_error_releases_capacity(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            with self.assertRaises(ZeroDivisionError):
                await run_shell(executor, 1, lambda: 1 / 0)
            value, _ = await asyncio.wait_for(run_shell(executor, 1, lambda: 5), timeout=1)
            self.assertEqual(value, 5)

    async def test_batched_dedup_and_isolation(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            with patch.object(executor, "submit", wraps=executor.submit) as submit:
                jobs = [run_batched_shell(executor, 4, (root, "x"), lambda r=root: r)
                        for root in ("a", "b", "a", "b", "c", "d")]
                outputs = await asyncio.gather(*jobs)
                self.assertEqual([x[0] for x in outputs], list("ababcd"))
                self.assertEqual(submit.call_count, 4)
                self.assertEqual(sum(x[3] for x in outputs), 2)
                self.assertTrue(all(x[2] == 4 for x in outputs))

    async def test_batch_cancellation_failure_and_retry(self):
        started, release = threading.Event(), threading.Event()

        def blocked():
            started.set()
            release.wait(2)
            return "shared"

        with ThreadPoolExecutor(max_workers=1) as executor:
            leader = asyncio.create_task(run_batched_shell(executor, 1, "x", blocked))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            follower = asyncio.create_task(run_batched_shell(executor, 1, "x", lambda: "duplicate"))
            await asyncio.sleep(0)
            leader.cancel()
            release.set()
            self.assertEqual((await follower)[0], "shared")
            with self.assertRaises(ZeroDivisionError):
                await run_batched_shell(executor, 1, "x", lambda: 1 / 0)
            self.assertEqual((await run_batched_shell(executor, 1, "x", lambda: "new"))[0], "new")
