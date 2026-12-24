"""No external API, Ray cluster, model or training loop needed."""

import asyncio
import os
import tempfile
import threading
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import torch

from hisearch.rubric.client import RubricClient
from hisearch.rubric.controller import RubricController, validate_training_configuration
from hisearch.rubric.core import RubricError
from hisearch.rubric.streaming import send_trajectory
from verl.experimental.agent_loop import agent_loop


from tests.test_tool_usage import scored_batch
from hisearch.rubric.controller import object_array
import numpy as np
import json

INITIAL_PATH = Path(__file__).resolve().parents[1] / "hisearch/rubric/criteria.json"


class JudgeServer:
    def __init__(self):
        self.requests = []

    def __call__(self, request):
        payload = json.loads(request.content)
        data = json.loads(payload["messages"][1]["content"])
        self.requests.append(data)
        assert set(data["trajectory"]) == {"trajectory_id", "question", "events"}
        answer = data["trajectory"]["events"][-1]["spans"][0]
        grades = {
            item["id"]: dict(
                status="pass" if answer["text"] == "supported answer" else "fail",
                evidence=[answer["id"]],
                reason="mock judgment",
            )
            for item in data["rubric_snapshot"]["rubrics"]
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"grades": grades})}}]
            },
        )


def trajectory(qid, group=None, number=0, *, passed=True, f1=0.6, valid=True):
    answer = "supported answer" if passed else "unsupported claim"
    return {
        "trajectory_id": f"{qid}:{number}",
        "group_id": group or qid,
        "qid": qid,
        "question": "Which relation is established?",
        "valid": valid,
        "f1": f1,
        "base_score": f1 if valid else -1.0,
        "events": [
            {
                "id": "question",
                "kind": "question",
                "text": "Which relation is established?",
            },
            {"id": "action_1", "kind": "action", "text": "search for the relation"},
            {
                "id": "obs_2",
                "kind": "observation",
                "text": "Visible evidence for the relation.",
            },
            {"id": "answer", "kind": "answer", "text": answer},
        ],
        "buckets": ["corpus"],
    }


def rubric_batch(uids, passes):
    batch = scored_batch(uids, [0.6] * len(uids))
    records = [
        trajectory(str(uid), str(uid), i, passed=passed)
        for i, (uid, passed) in enumerate(zip(uids, passes))
    ]
    batch.non_tensor_batch.update(
        {
            "extra_info": object_array(
                [
                    {"qid": r["qid"], "question": r["question"], "is_validation": False}
                    for r in records
                ]
            ),
            "rubric_events": object_array([r["events"][1:] for r in records]),
            "retrieval_request_id": object_array([r["trajectory_id"] for r in records]),
            "reward/format_pass": np.ones(len(uids)),
            "reward/failed_rollout": np.zeros(len(uids)),
        }
    )
    batch.meta_info["reward_extra_keys"] += [
        "reward/format_pass",
        "reward/failed_rollout",
    ]
    return batch


class StreamingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        env = patch.dict(os.environ, HISEARCH_RUBRIC_API_KEY="offline")
        env.start()
        self.addCleanup(env.stop)
        self.batch = rubric_batch(["a"] * 5 + ["b"] * 5, [True, False] * 5)
        self.batch.meta_info["global_steps"] = 1
        self.server = JudgeServer()

    def controller(self, streaming=True, handler=None):
        config = dict(
            initial_path=str(INITIAL_PATH),
            output_dir=str(self.tmp / str(streaming)),
            fixed=True,
            streaming=streaming,
        )
        client = RubricClient(
            dict(
                base_url="http://mock.invalid/v1",
                model="local",
                retries=0,
                concurrency=2,
            ),
            transport=httpx.MockTransport(handler or self.server),
        )
        controller = RubricController(config, client=client)
        self.addCleanup(controller.pool.shutdown)
        controller.begin_step(1)
        return controller

    def row(self, i):
        data = self.batch.non_tensor_batch
        return (
            dict(uid=data["uid"][i], extra_info=data["extra_info"][i]),
            dict(
                retrieval_request_id=data["retrieval_request_id"][i],
                rubric_events=data["rubric_events"][i],
                reward_extra_info={
                    "reward/format_pass": 1.0,
                    "metrics/forced_final_answer": False,
                },
            ),
        )

    def test_real_worker_hook_before_gather_and_final_reorder(self):
        started = threading.Event()

        async def handler(request):
            started.set()
            return self.server(request)

        c = self.controller(handler=handler)
        worker = object.__new__(agent_loop.AgentLoopWorker)
        worker.rollout_config = SimpleNamespace(
            temperature=1,
            top_p=1,
            top_k=0,
            calculate_log_probs=False,
            agent=SimpleNamespace(default_agent_loop="stream-test"),
        )
        worker.config = SimpleNamespace(data={})
        worker.server_manager = worker.tokenizer = worker.processor = (
            worker.dataset_cls
        ) = None
        worker._postprocess = MagicMock()

        async def post(output, validate, **kwargs):
            i = int(kwargs["retrieval_request_id"].split(":")[-1])
            if i == 1:
                # A real HTTP mock must have seen another trajectory before this one finishes.
                self.assertTrue(await asyncio.to_thread(started.wait, 3))
            return SimpleNamespace(extra_fields=self.row(i)[1])

        worker._agent_loop_postprocess = post

        async def generate():
            await asyncio.gather(
                *(worker.generate_sequences(b) for b in self.batch.chunk(2))
            )

        with c.rollout_stream(self.batch):
            path = self.batch.meta_info["rubric_stream"]
            with (
                patch.dict(agent_loop._agent_loop_registry, {"stream-test": {}}),
                patch.object(
                    agent_loop.RolloutTraceConfig,
                    "get_instance",
                    return_value=SimpleNamespace(max_samples_per_step_per_worker=None),
                ),
                patch.object(
                    agent_loop, "rollout_trace_attr", return_value=nullcontext()
                ),
                patch.object(
                    agent_loop.hydra.utils,
                    "instantiate",
                    return_value=SimpleNamespace(run=AsyncMock()),
                ),
            ):
                asyncio.run(generate())
            self.batch.reorder(torch.arange(9, -1, -1))
            c.start_scoring(self.batch)
            c.score_batch(self.batch)
            self.assertEqual(c.stream.stats["early_submitted"], 10)
            self.assertEqual(c.stream.stats["submitted_at_join"], 0)
            self.assertEqual(len(self.server.requests), 10)
            self.assertEqual(
                list(self.batch.non_tensor_batch["rubric/passed"]), [0, 5] * 5
            )
            self.assertEqual(
                c.finish_step(self.batch)["rubric/stream/early_submitted"], 10
            )
        self.assertFalse(Path(path).exists())
        self.assertNotIn("rubric_stream", self.batch.meta_info)

    def test_duplicate_late_invalid_and_missing_worker(self):
        batch = self.batch
        batch.non_tensor_batch["reward/format_pass"][3] = 0
        c = self.controller()
        with c.rollout_stream(batch):
            path = batch.meta_info["rubric_stream"]
            for i in [4, 0, 4, 2]:
                asyncio.run(send_trajectory(path, *self.row(i)))
            kwargs, fields = self.row(3)
            fields["reward_extra_info"]["reward/format_pass"] = 0
            asyncio.run(send_trajectory(path, kwargs, fields))
            kwargs, fields = self.row(5)
            kwargs["extra_info"] = dict(kwargs["extra_info"], is_validation=True)
            asyncio.run(send_trajectory(path, kwargs, fields))
            asyncio.run(send_trajectory(path + ".lost", *self.row(6)))
            c.start_scoring(batch)
            c.score_batch(batch)
            self.assertEqual(len(self.server.requests), 9)
            self.assertEqual(c.stream.stats["early_submitted"], 3)
            self.assertEqual(c.stream.stats["submitted_at_join"], 6)
            self.assertEqual(batch.non_tensor_batch["rubric/passed"][3], 0)
            self.assertFalse(batch.non_tensor_batch["rubric/ignored"].any())

    def test_ledger_changed_fails_closed(self):
        c = self.controller()
        with self.assertRaisesRegex(RubricError, "differs from the final"):
            with c.rollout_stream(self.batch):
                path = self.batch.meta_info["rubric_stream"]
                asyncio.run(send_trajectory(path, *self.row(1)))
                self.batch.non_tensor_batch["rubric_events"][1][-1]["text"] = "changed"
                c.start_scoring(self.batch)
                c.score_batch(self.batch)
        self.assertFalse(Path(path).exists())
        self.assertFalse(c.workflow.records)
        self.assertNotIn("rubric/version", self.batch.non_tensor_batch)

    def test_cancel_rollout_cleans_socket_and_stops_requests(self):
        started, cancelled = threading.Event(), threading.Event()

        async def never(request):
            started.set()
            try:
                await asyncio.sleep(60)
            finally:
                cancelled.set()

        c = self.controller(handler=never)
        with self.assertRaisesRegex(RuntimeError, "rollout failed"):
            with c.rollout_stream(self.batch):
                path = self.batch.meta_info["rubric_stream"]
                asyncio.run(send_trajectory(path, *self.row(0)))
                self.assertTrue(started.wait(2))
                raise RuntimeError("rollout failed")
        self.assertTrue(cancelled.is_set())
        self.assertIsNone(c.pending)
        self.assertFalse(Path(path).exists())
        self.assertFalse(c.workflow.records)

    def test_disabled_and_guards(self):
        c = self.controller(streaming=False)
        with c.rollout_stream(self.batch):
            self.assertNotIn("rubric_stream", self.batch.meta_info)
            c.start_scoring(self.batch)
            c.score_batch(self.batch)
        self.assertEqual(len(self.server.requests), 10)
        c = self.controller()
        self.batch.meta_info["validate"] = True
        with self.assertRaises(RubricError), c.rollout_stream(self.batch):
            self.fail()
        with self.assertRaisesRegex(RubricError, "one node"):
            validate_training_configuration(
                dict(
                    algorithm=dict(
                        rubric=dict(enabled=True, fixed=True, streaming=True)
                    ),
                    actor_rollout_ref=dict(actor={}),
                    trainer=dict(nnodes=2),
                )
            )

    def test_fatal_judge_aborts_before_join(self):
        async def fail(request):
            raise RuntimeError("judge unavailable")

        c = self.controller(handler=fail)
        with self.assertRaisesRegex(RuntimeError, "judge unavailable"):
            with c.rollout_stream(self.batch):
                asyncio.run(
                    send_trajectory(self.batch.meta_info["rubric_stream"], *self.row(0))
                )
                c.start_scoring(self.batch)
                c.score_batch(self.batch)
        self.assertFalse(c.workflow.records)
        self.assertIsNone(c.pending)

    def test_abort_after_sealing_cancels_inflight(self):
        started, cancelled = threading.Event(), threading.Event()

        async def slow(request):
            started.set()
            try:
                await asyncio.sleep(5)
            finally:
                cancelled.set()

        c = self.controller(handler=slow)
        with self.assertRaisesRegex(RuntimeError, "log prob failed"):
            with c.rollout_stream(self.batch):
                c.start_scoring(self.batch)
                self.assertTrue(started.wait(2))
                raise RuntimeError("log prob failed")
        self.assertTrue(cancelled.is_set())
        self.assertIsNone(c.pending)
        self.assertFalse(c.workflow.records)
