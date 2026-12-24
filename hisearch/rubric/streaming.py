"""Send judge-visible data to a single driver-side grading session during rollout."""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from collections import Counter
from concurrent.futures import Future
from contextlib import suppress

from hisearch.rubric.core import RubricError, public_trajectory, validate_events

_LIMIT = 2 * 1024 * 1024


def _identity(record):
    # Batch balancing can reorder rows. Only reuse a result for the exact same
    # group, question, token ledger, trajectory and forced-answer indicator.
    return {
        **public_trajectory(record),
        "group_id": record["group_id"],
        "qid": record["qid"],
        "forced_final_answer": record["forced_final_answer"],
    }


async def send_trajectory(path, kwargs, fields):
    """Best effort. The socket message omits credentials, reference answers and scores."""
    info = kwargs.get("extra_info") or {}
    reward = fields.get("reward_extra_info") or {}
    if (
        info.get("is_validation")
        or not reward.get("reward/format_pass")
        or reward.get("reward/failed_rollout")
        or not fields.get("retrieval_request_id")
        or fields.get("rubric_events") is None
    ):
        return
    question = str(info["question"])
    record = {
        "group_id": str(kwargs["uid"]),
        "trajectory_id": str(fields["retrieval_request_id"]),
        "qid": str(info["qid"]),
        "question": question,
        "forced_final_answer": bool(reward.get("metrics/forced_final_answer", False)),
        "events": [
            {"id": "question", "kind": "question", "text": question},
            *fields["rubric_events"],
        ],
    }
    data = json.dumps(_identity(record), ensure_ascii=False).encode() + b"\n"
    if len(data) > _LIMIT:
        return

    async def send():
        reader, writer = await asyncio.open_unix_connection(path)
        try:
            writer.write(data)
            await writer.drain()
            # Acknowledgement before gather returns prevents a race with sealing.
            await reader.readexactly(1)
        finally:
            writer.close()

    try:
        await asyncio.wait_for(send(), timeout=2)
    except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError):
        # The authoritative batch fills missing records in the SAME session.
        return


class StepStream:
    """One private Unix socket per attempt. Only the driver thread handles tensors."""

    def __init__(self, workflow, prompts):
        self.workflow = workflow
        self.remaining = Counter(
            (str(uid), str(info["qid"]))
            for uid, info in zip(
                prompts.non_tensor_batch["uid"],
                prompts.non_tensor_batch["extra_info"],
                strict=True,
            )
        )
        self.ready = Future()
        self.batch = Future()
        self.tasks = {}
        self.early = {}
        self.stats = {}
        self.started = None
        self.failure = None
        self.loop = self.owner = None

    def cancel(self):
        # Model-side failure after sealing must also interrupt HTTP retries.
        if self.loop is not None:
            with suppress(RuntimeError):  # the background loop already closed
                self.loop.call_soon_threadsafe(self.owner.cancel)

    def run(self):
        try:
            return asyncio.run(self._serve())
        except BaseException as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            raise

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.owner = asyncio.current_task()
        async with self.workflow.client.grade_session(self.workflow.frozen) as grade:
            self.grade = grade
            try:
                with tempfile.TemporaryDirectory(
                    prefix="rubric-", dir="/tmp"
                ) as directory:
                    path = directory + "/judge.sock"
                    server = await asyncio.start_unix_server(
                        self._receive, path, limit=_LIMIT, backlog=256
                    )
                    async with server:
                        self.ready.set_result(path)
                        records = await asyncio.wrap_future(self.batch)
                if records is None:
                    return None
                if self.failure is not None:
                    raise self.failure
                scored = await self.workflow.score_groups(
                    records, grade_many=self._collect
                )
                self.elapsed = (
                    time.monotonic() - self.started if self.started is not None else 0.0
                )
                return scored
            finally:
                for task in self.tasks.values():
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*self.tasks.values(), return_exceptions=True)

    async def _receive(self, reader, writer):
        try:
            data = await asyncio.wait_for(reader.readline(), timeout=2)
            if (
                not data.endswith(b"\n")
                or self.batch.done()
                or self.failure is not None
            ):
                return
            row = json.loads(data)
            if not isinstance(row, dict):
                return
            validate_events(row)
            key = row["group_id"], row["qid"]
            tid = row["trajectory_id"]
            if self.remaining[key] and tid not in self.tasks:
                self.remaining[key] -= 1
                self.early[tid] = row
                self._submit(row)
            writer.write(b"1")
            await writer.drain()
        except (KeyError, TypeError, ValueError, OSError, asyncio.TimeoutError):
            # Unexpected inputs cannot authorize grading or replace an accepted record.
            return
        finally:
            writer.close()

    def _submit(self, row):
        if self.started is None:
            self.started = time.monotonic()
        task = asyncio.create_task(self.grade(row))
        self.tasks[row["trajectory_id"]] = task
        task.add_done_callback(self._check_failure)

    def _check_failure(self, task):
        # A recoverable per-row failure returns None. A fatal judge exception
        # must stop new calls even if the rollout has not finished yet.
        if (
            not self.batch.done()
            and not task.cancelled()
            and task.exception() is not None
        ):
            self.failure = task.exception()
            for other in self.tasks.values():
                if not other.done():
                    other.cancel()

    async def _collect(self, snapshot, valid):
        sealed = time.monotonic()
        by_id = {row["trajectory_id"]: row for row in valid}
        if len(by_id) != len(valid) or any(
            tid not in by_id or _identity(by_id[tid]) != row
            for tid, row in self.early.items()
        ):
            raise RubricError(
                "Streamed trajectory differs from the final rollout batch"
            )
        self.stats = {
            "early_submitted": len(self.early),
            "early_finished": sum(task.done() for task in self.tasks.values()),
            "submitted_at_join": len(valid) - len(self.early),
            "lead_seconds": sealed - self.started if self.started is not None else 0.0,
        }
        for row in valid:
            if row["trajectory_id"] not in self.tasks:
                self._submit(row)
        return await asyncio.gather(
            *(self.tasks[row["trajectory_id"]] for row in valid)
        )
