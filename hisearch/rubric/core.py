"""Fixed process criteria and shared within-question masks (Equations 5–6)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import uuid
from collections import defaultdict
from pathlib import Path

STATUSES = {"pass", "fail", "not_applicable", "uncertain"}
ITEM_FIELDS = {
    "id",
    "revision",
    "criterion",
    "applicability",
    "pass_conditions",
    "fail_conditions",
    "exceptions",
}


class RubricError(ValueError):
    pass


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def validate_item(item):
    if not isinstance(item, dict) or set(item) != ITEM_FIELDS:
        raise RubricError(
            "A rubric must have exactly the documented item fields (weights are fixed at 0.1)"
        )
    for key in ("id", "criterion", "applicability"):
        if not isinstance(item[key], str) or not item[key].strip():
            raise RubricError(f"Invalid rubric {key}")
    if type(item["revision"]) is not int or item["revision"] < 0:
        raise RubricError("Invalid rubric revision")
    for key in ("pass_conditions", "fail_conditions", "exceptions"):
        if not isinstance(item[key], list) or any(
            not isinstance(s, str) or not s.strip() for s in item[key]
        ):
            raise RubricError(f"Invalid rubric {key}")
    if not item["pass_conditions"] or not item["fail_conditions"]:
        raise RubricError("A rubric needs observable pass and fail conditions")
    return copy.deepcopy(item)


def validate_snapshot(value):
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "version",
        "effective_from_step",
        "origin",
        "rubrics",
    }:
        raise RubricError("Invalid rubric snapshot schema")
    if (
        value["schema_version"] != 1
        or type(value["version"]) is not int
        or value["version"] < 0
    ):
        raise RubricError("Invalid snapshot version")
    if (
        type(value["effective_from_step"]) is not int
        or value["effective_from_step"] < 1
    ):
        raise RubricError("Invalid effective step")
    if not isinstance(value["origin"], str) or not value["origin"].strip():
        raise RubricError("Snapshot origin is required")
    items = value["rubrics"]
    if not isinstance(items, list) or len(items) != 5:
        raise RubricError("Exactly five active rubrics are required")
    items = [validate_item(item) for item in items]
    if len({item["id"] for item in items}) != 5:
        raise RubricError("Rubric ids must be unique")
    return {**copy.deepcopy(value), "rubrics": items}


def load_snapshot(path):
    return validate_snapshot(json.loads(Path(path).read_text(encoding="utf-8")))


def public_trajectory(record):
    """Whitelist judge-visible fields; never send reference answers or F1."""
    return {
        "trajectory_id": record["trajectory_id"],
        "question": record["question"],
        "events": [
            {key: event[key] for key in ("id", "kind", "text")}
            for event in record["events"]
        ],
        "forced_final_answer": record["forced_final_answer"],
    }


def visible_events(tokenizer, response_ids, response_mask):
    """Recover the exact delivered token spans, after every observation cutoff.

    Mask-zero spans can also contain environment prefills; they remain explicitly
    observed context. An executed tool whose output was never appended contributes
    no observation. No backend result or reconstructed chat message is consulted.
    """
    if len(response_ids) != len(response_mask) or any(
        x not in (0, 1) for x in response_mask
    ):
        raise RubricError("Unaligned visible response token mask")
    events = []
    start = 0
    while start < len(response_ids):
        end = start + 1
        while end < len(response_ids) and response_mask[end] == response_mask[start]:
            end += 1
        kind = "action" if response_mask[start] else "observation"
        identifier = f"{'action' if response_mask[start] else 'obs'}_{len(events) + 1}"
        events.append(
            {
                "id": identifier,
                "kind": kind,
                "text": tokenizer.decode(
                    response_ids[start:end], skip_special_tokens=False
                ),
                "token_start": start,
                "token_end": end,
            }
        )
        start = end
    if events and events[-1]["kind"] == "action":
        events[-1]["kind"] = "answer"
        events[-1]["id"] = "answer"
    return events


def validate_events(record):
    if not isinstance(record.get("trajectory_id"), str) or not record["trajectory_id"]:
        raise RubricError("Missing trajectory id")
    if not isinstance(record.get("question"), str) or not record["question"].strip():
        raise RubricError("Missing original question")
    events = record.get("events")
    if not isinstance(events, list) or not events:
        raise RubricError("Missing final actor-visible events")
    ids = []
    for event in events:
        if not isinstance(event, dict) or not all(
            isinstance(event.get(k), str) for k in ("id", "kind", "text")
        ):
            raise RubricError("Invalid visible event")
        if not event["id"] or event["kind"] not in {
            "question",
            "action",
            "observation",
            "answer",
        }:
            raise RubricError("Invalid visible event identity")
        ids.append(event["id"])
    if len(ids) != len(set(ids)) or not any(
        e["kind"] == "answer" and e["text"].strip() for e in events
    ):
        raise RubricError("Duplicate event ids or missing final answer")


def validate_grades(value, snapshot, record):
    if (
        not isinstance(value, dict)
        or set(value) != {"grades"}
        or not isinstance(value["grades"], list)
    ):
        raise RubricError("Judge must return an object with a grades list")
    events = {event["id"]: event["text"] for event in record["events"]}
    required = {"rubric_id", "status", "evidence", "reason"}
    grades = {}
    for grade in value["grades"]:
        if not isinstance(grade, dict) or set(grade) != required:
            raise RubricError("Invalid rubric grade schema")
        identifier = grade["rubric_id"]
        if identifier in grades or grade["status"] not in STATUSES:
            raise RubricError("Duplicate rubric grade or invalid status")
        if (
            not isinstance(grade["reason"], str)
            or not grade["reason"].strip()
            or not isinstance(grade["evidence"], list)
        ):
            raise RubricError("Missing grade reason/evidence")
        for evidence in grade["evidence"]:
            if not isinstance(evidence, dict) or set(evidence) != {"event_id", "quote"}:
                raise RubricError("Invalid evidence reference")
            event_id, quote = evidence["event_id"], evidence["quote"]
            if (
                event_id not in events
                or not isinstance(quote, str)
                or not quote.strip()
                or quote not in events[event_id]
            ):
                raise RubricError(
                    "Judge evidence is not a verbatim quote of a visible event"
                )
        if grade["status"] in {"pass", "fail"} and not grade["evidence"]:
            raise RubricError("Clear grades require visible evidence")
        grades[identifier] = copy.deepcopy(grade)
    if set(grades) != {item["id"] for item in snapshot["rubrics"]}:
        raise RubricError("Judge must grade exactly the five active rubric ids")
    return {item["id"]: grades[item["id"]] for item in snapshot["rubrics"]}


def combine_group_rewards(records, grades, *, omit=None):
    if len(records) != len(grades):
        raise RubricError("Unaligned trajectory and grade lists")
    missing = {i for i, r in enumerate(records) if r["valid"] and grades[i] is None}
    valid = [i for i, r in enumerate(records) if r["valid"] and i not in missing]
    no_pair = len(records) - len(missing) < 2
    ids = [k for k in grades[valid[0]] if k != omit] if valid else []
    active = [
        k for k in ids if all(grades[i][k]["status"] in {"pass", "fail"} for i in valid)
    ]
    results = []
    for i, row in enumerate(records):
        passed = (
            sum(grades[i][k]["status"] == "pass" for k in active) if i in valid else 0
        )
        bonus = 0.1 * passed
        results.append(
            dict(
                score=row["base_score"] + bonus,
                bonus=bonus,
                passed=passed,
                ungraded=i in missing,
                ignored=i in missing or no_pair,
                masked_items=len(ids) - len(active),
            )
        )
    return results


class RubricWorkflow:
    def __init__(self, initial, output_dir, client, omit=None):
        self.active = initial
        self.client = client
        self.output_dir = Path(output_dir)
        self.step = None
        self.completed_step = 0
        self.omit = omit
        if omit and omit not in {item["id"] for item in initial["rubrics"]}:
            raise RubricError(f"Unknown criterion {omit}")

    def begin_step(self, step):
        if (
            self.step is not None
            or step != self.completed_step + 1
            or self.active["effective_from_step"] > step
        ):
            raise RubricError(
                "Rubric outer steps must be sequential and non-overlapping"
            )
        self.step = step
        self.frozen = copy.deepcopy(self.active)
        self.records = []
        self._seen_groups = set()
        self.attempt_id = uuid.uuid4().hex
        self.step_dir = self.output_dir / "steps" / f"{step:06d}-{self.attempt_id}"
        atomic_json(self.step_dir / "used_snapshot.json", self.frozen)
        return copy.deepcopy(self.frozen)

    async def score_groups(self, records, *, grade_many=None):
        if self.step is None:
            raise RubricError("begin_step must precede scoring")
        group_ids = {r["group_id"] for r in records}
        if self._seen_groups & group_ids:
            raise RubricError(
                "A question group cannot be scored twice in an outer step"
            )
        valid_records = []
        for record in records:
            if not math.isfinite(record["base_score"]):
                raise RubricError("Nonfinite base reward")
            if record["valid"]:
                validate_events(record)
                if not 0 <= record["f1"] <= 1 or not math.isclose(
                    record["base_score"], record["f1"], abs_tol=1e-6
                ):
                    raise RubricError(
                        "Rubric reward requires raw F1; disable other scalar reward additions"
                    )
                valid_records.append(record)
        values = await (grade_many or self.client.grade_many)(
            self.frozen, valid_records
        )
        grade_by_id = dict(
            zip((r["trajectory_id"] for r in valid_records), values, strict=True)
        )
        groups = defaultdict(list)
        for record in records:
            groups[record["group_id"]].append(record)
        outputs = {}
        for group in groups.values():
            grades = [grade_by_id.get(r["trajectory_id"]) for r in group]
            rewards = combine_group_rewards(group, grades, omit=self.omit)
            for record, grade, score in zip(group, grades, rewards, strict=True):
                saved = {
                    **copy.deepcopy(record),
                    "grades": grade,
                    **score,
                    "step": self.step,
                    "split": "train",
                    "rubric_version": self.frozen["version"],
                    "snapshot_hash": digest(self.frozen),
                }
                self.records.append(saved)
                outputs[record["trajectory_id"]] = saved
        self._seen_groups.update(group_ids)
        with (self.step_dir / "all_sampled.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            for record in records:
                stream.write(
                    json.dumps(
                        outputs[record["trajectory_id"]],
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
        return [outputs[r["trajectory_id"]] for r in records]

    def close_step(self):
        self.completed_step = self.step
        self.step = None
        self.records.clear()

    def state_dict(self):
        return dict(
            step=self.completed_step, criteria=digest(self.active), omit=self.omit
        )

    def restore(self, value, completed_step):
        if value != dict(
            step=completed_step, criteria=digest(self.active), omit=self.omit
        ):
            raise RubricError("Checkpoint and fixed criteria do not match")
        self.completed_step = completed_step
