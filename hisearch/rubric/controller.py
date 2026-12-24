"""Overlap grading with training on the driver."""

from __future__ import annotations

import asyncio
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np

from hisearch.rubric.core import RubricError, RubricWorkflow, atomic_json, load_snapshot
from hisearch.rubric.client import RubricClient


def validate_training_configuration(config):
    algorithm = config.get("algorithm", {})
    if not algorithm.get("rubric", {}).get("enabled", False):
        return
    actor = config["actor_rollout_ref"]["actor"]
    if (
        algorithm["rubric"].get("streaming")
        and config.get("trainer", {}).get("nnodes", 1) != 1
    ):
        raise RubricError("Streaming grading requires one node")
    loss = "vanilla"
    if (
        algorithm.get("adv_estimator") != "grpo"
        or actor.get("policy_loss", {}).get("loss_mode") != loss
    ):
        raise RubricError(
            f"Five-rubric training requires GRPO advantages and {loss} loss"
        )
    if algorithm.get("filter_groups", {}).get("enable", False):
        raise RubricError("Vanilla Rubric GRPO requires unfiltered groups")
    if algorithm.get("use_kl_in_reward", False):
        raise RubricError("Rubric reward requires use_kl_in_reward=false")
    reward = config.get("custom_reward_function") or config.get("reward", {}).get(
        "custom_reward_function", {}
    )
    kwargs = reward.get("reward_kwargs", {})
    if (
        reward.get("name") != "hisearch_reward"
        or kwargs.get("reward_metric", "f1") != "f1"
        or kwargs.get("enable_length_decay", False)
    ):
        raise RubricError("Use hisearch_reward with raw F1 and length decay disabled")
    rubric = algorithm["rubric"]
    if rubric.get("per_item_reward", 0.1) != 0.1:
        raise RubricError("Each passed rubric must contribute exactly 0.1")


def object_array(values):
    array = np.empty(len(values), dtype=object)
    array[:] = values
    return array


class RubricController:
    def __init__(self, config, *, client=None):
        self.config = dict(config)
        if self.config.get("per_item_reward", 0.1) != 0.1:
            raise RubricError("Rubric pass reward is fixed at 0.1")
        initial = load_snapshot(config["initial_path"])
        self.client = client or RubricClient(config["judge"])
        self.vanilla = True
        self.stream = self.pending = None
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rubric")
        self.workflow = RubricWorkflow(
            initial, config["output_dir"], self.client, config.get("omit")
        )

    def begin_step(self, step):
        self.wall_seconds = 0.0
        self.ignored_ids = set()
        self.usage_before = dict(getattr(self.client, "usage", {}))
        return self.workflow.begin_step(step)

    @staticmethod
    def _column(batch, name, default=None):
        return batch.non_tensor_batch.get(name, [default] * len(batch))

    def _records(self, batch):
        metadata = self._column(batch, "extra_info", {})
        events = self._column(batch, "rubric_events")
        identifiers = self._column(batch, "retrieval_request_id")
        format_pass = self._column(batch, "reward/format_pass")
        failed = self._column(batch, "reward/failed_rollout", 0)
        forced = self._column(batch, "metrics/forced_final_answer", False)
        f1 = self._column(batch, "reward/f1")
        base = batch.batch["rm_scores"].sum(-1).detach().cpu().tolist()
        records = []
        for i, uid in enumerate(batch.non_tensor_batch["uid"]):
            info = metadata[i] or {}
            if info.get("is_validation", False):
                raise RubricError("Validation trajectories must never enter training")
            if format_pass[i] is None or f1[i] is None:
                raise RubricError("Base reward must expose format_pass and raw F1")
            valid = bool(format_pass[i]) and not bool(failed[i])
            if valid and events[i] is None:
                raise RubricError(
                    "Missing final-visible token ledger: enable the hybrid rubric agent path"
                )
            qid = str(info.get("qid", ""))
            question = str(info.get("question", ""))
            if not qid or not question:
                raise RubricError(
                    "Rubric training needs qid and original question metadata"
                )
            ledger = [{"id": "question", "kind": "question", "text": question}] + list(
                events[i] or []
            )
            trace = self._column(batch, "tool_trace", [])[i] or []
            buckets = set()
            for event in trace:
                scope = event.get("scope", event.get("tool_name", "unknown"))
                buckets.add(
                    str(
                        scope.get("type", "unknown")
                        if isinstance(scope, dict)
                        else scope
                    )
                )
                if event.get("truncated"):
                    buckets.add("truncated")
                if event.get("status") not in (None, "ok", "no_hits"):
                    buckets.add("execution_failure")
            records.append(
                {
                    "trajectory_id": str(identifiers[i] or f"{uid}:{i}"),
                    "group_id": str(uid),
                    "qid": qid,
                    "question": question,
                    "events": ledger,
                    "valid": valid,
                    "forced_final_answer": bool(forced[i]),
                    "format_invalid": not bool(format_pass[i]),
                    "failed_rollout": bool(failed[i]),
                    "f1": float(f1[i]),
                    "base_score": float(base[i]),
                    "buckets": sorted(buckets),
                }
            )
        if len(set(r["trajectory_id"] for r in records)) != len(records):
            raise RubricError("Duplicate rubric trajectory IDs")
        return records

    @contextmanager
    def rollout_stream(self, prompts):
        """Keep credentials and the frozen scoring session on the trainer only."""
        if not self.config.get("streaming", False):
            yield
            return
        from hisearch.rubric.streaming import StepStream

        if (
            not self.vanilla
            or self.stream is not None
            or self.pending is not None
            or self.workflow.step is None
            or prompts.meta_info.get("validate")
            or prompts.meta_info.get("global_steps") != self.workflow.step
        ):
            raise RubricError(
                "Expected one training stream for the current vanilla GRPO step"
            )
        stream = self.stream = StepStream(self.workflow, prompts)
        job = self.pool.submit(stream.run)
        try:
            prompts.meta_info["rubric_stream"] = stream.ready.result()
            self.pending = job
            yield
        except BaseException:
            if not stream.batch.done():
                stream.batch.set_result(None)
            elif not job.done():
                stream.cancel()
            # Preserve the trainer's original exception after cleanup.
            with suppress(Exception, asyncio.CancelledError):
                job.result()
            raise
        else:
            if not stream.batch.done():
                stream.batch.set_result(None)
            job.result()
        finally:
            prompts.meta_info.pop("rubric_stream", None)
            self.stream = self.pending = None

    def _score(self, records):
        started = time.monotonic()
        scored = asyncio.run(self.workflow.score_groups(records))
        self.wall_seconds += time.monotonic() - started
        return scored

    def start_scoring(self, batch):
        """Submit only host-side records. Only the trainer thread touches tensors."""
        if self.stream is not None:
            if self.stream.batch.done():
                raise RubricError("Scoring batch already submitted")
            self.stream.batch.set_result(self._records(batch))
            return
        if not self.vanilla or self.pending is not None:
            raise RubricError("Expected one Vanilla GRPO scoring task per step")
        self.pending = self.pool.submit(self._score, self._records(batch))

    def score_batch(self, batch):
        if "rubric/version" in batch.non_tensor_batch:
            if not all(
                int(v) == self.workflow.frozen["version"]
                for v in batch.non_tensor_batch["rubric/version"]
            ):
                raise RubricError("Mixed rubric versions inside one outer step")
            return batch
        if self.pending is None:
            scored = self._score(self._records(batch))
        else:
            if self.stream is not None and not self.stream.batch.done():
                raise RubricError("Stream must be sealed before scoring")
            pending, self.pending = self.pending, None
            scored = pending.result()
            if self.stream is not None:
                self.wall_seconds = self.stream.elapsed
            identifiers = self._column(batch, "retrieval_request_id")
            for i, (row, uid) in enumerate(
                zip(scored, batch.non_tensor_batch["uid"], strict=True)
            ):
                if row["group_id"] != str(uid) or row["trajectory_id"] != str(
                    identifiers[i] or f"{uid}:{i}"
                ):
                    raise RubricError("Batch order changed during scoring")
        reward_tensor = batch.batch["rm_scores"].clone()
        for i, row in enumerate(scored):
            if row["bonus"]:
                positions = (
                    batch.batch["response_mask"][i].nonzero(as_tuple=False).flatten()
                )
                if not len(positions):
                    raise RubricError(
                        "A valid rubric reward needs a generated response token"
                    )
                reward_tensor[i, int(positions[-1])] += row["bonus"]
        batch.batch["rm_scores"] = reward_tensor
        columns = {
            "score": [r["score"] for r in scored],
            "reward/total": [r["score"] for r in scored],
            "reward/rubric": [r["bonus"] for r in scored],
            "rubric/passed": [r["passed"] for r in scored],
            "rubric/masked_items": [r["masked_items"] for r in scored],
            "rubric/version": [r["rubric_version"] for r in scored],
        }
        if self.vanilla:
            # Keep the original scores in the audit dump. Excluded rows are
            # never part of GRPO statistics, loss, or the retained count.
            columns["rubric/ungraded"] = [int(r["ungraded"]) for r in scored]
            columns["rubric/ignored"] = [int(r["ignored"]) for r in scored]
            excluded = [i for i, r in enumerate(scored) if r["ignored"]]
            if excluded:
                self.ignored_ids.update(scored[i]["trajectory_id"] for i in excluded)
                mask = batch.batch["response_mask"].clone()
                mask[excluded] = 0
                batch.batch["response_mask"] = mask
                # Every rank must take the same branch even if all locally
                # assigned rows succeeded.
                batch.meta_info["rubric_has_ignored"] = True
        for key, values in columns.items():
            batch.non_tensor_batch[key] = np.asarray(values)
        batch.non_tensor_batch["rubric_trajectory_id"] = object_array(
            [r["trajectory_id"] for r in scored]
        )
        keys = list(batch.meta_info.get("reward_extra_keys", []))
        batch.meta_info["reward_extra_keys"] = list(dict.fromkeys(keys + list(columns)))
        return batch

    def finish_step(self, retained_batch):
        metrics = {
            "rubric/judge/wall_seconds": self.wall_seconds,
            "rubric/judge/ignored_trajectories": len(self.ignored_ids),
            "rubric/retained/trajectories": len(retained_batch) - len(self.ignored_ids),
        }
        if self.stream is not None:
            metrics.update(
                {f"rubric/stream/{k}": v for k, v in self.stream.stats.items()}
            )
        self.workflow.close_step()
        return metrics

    def save_checkpoint(self, path):
        if self.workflow.step is not None:
            raise RubricError(
                "Cannot checkpoint in the middle of a rubric scoring step"
            )
        atomic_json(Path(path) / "rubric_state.json", self.workflow.state_dict())

    def abort_step(self, reason):
        self.workflow.close_step()

    def load_checkpoint(self, path, completed_step):
        state_path = Path(path) / "rubric_state.json"
        if not state_path.is_file():
            raise RubricError(
                "Resume requires the rubric state saved with the policy checkpoint"
            )
        state = json.loads(state_path.read_text())
        self.workflow.restore(state, completed_step)
