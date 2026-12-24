"""OpenAI-compatible JSON transport for the local rubric grader."""

from __future__ import annotations

from contextlib import asynccontextmanager
import asyncio
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from hisearch.rubric.core import (
    RubricError,
    atomic_json,
    digest,
    public_trajectory,
    validate_grades,
)

SPAN_GRADE_PROMPT = (
    (Path(__file__).parents[1] / "prompts/grader.txt").read_text().strip()
)


def _span_input(record):
    trajectory = public_trajectory(record)
    citations = {}
    for event in trajectory["events"]:
        spans = []
        for match in re.finditer(r"(?s).{1,240}(?=\s|\Z)|.{1,240}", event.pop("text")):
            identifier = f"s{len(citations) + 1}"
            quote = match[0]
            spans.append({"id": identifier, "text": quote})
            citations[identifier] = {"event_id": event["id"], "quote": quote}
        event["spans"] = spans
    return trajectory, citations


def _span_grade_schema(snapshot):
    grade = {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["pass", "fail", "uncertain", "not_applicable"],
            },
            "evidence": {
                "type": "array",
                "items": {"type": "string", "pattern": "^s[0-9]+$"},
                "maxItems": 2,
            },
            "reason": {"type": "string"},
        },
        "required": ["status", "evidence", "reason"],
        "additionalProperties": False,
    }
    ids = [item["id"] for item in snapshot["rubrics"]]
    return {
        "type": "object",
        "properties": {
            "grades": {
                "type": "object",
                "properties": {identifier: grade for identifier in ids},
                "required": ids,
                "additionalProperties": False,
            }
        },
        "required": ["grades"],
        "additionalProperties": False,
    }


def _validate_span_grades(value, snapshot, record, citations):
    grades = value.get("grades")
    if set(value) != {"grades"} or not isinstance(grades, dict):
        raise RubricError("Judge must return grades keyed by the five rubric IDs")
    anchored = []
    for identifier, grade in grades.items():
        if not isinstance(grade, dict) or set(grade) != {
            "status",
            "evidence",
            "reason",
        }:
            raise RubricError("Invalid rubric grade schema")
        refs = grade["evidence"]
        if (
            not isinstance(refs, list)
            or len(refs) > 2
            or any(not isinstance(ref, str) or ref not in citations for ref in refs)
        ):
            raise RubricError("Judge cites a span absent from the visible event ledger")
        anchored.append(
            {
                **grade,
                "rubric_id": identifier,
                "evidence": [citations[ref] for ref in refs],
            }
        )
    return validate_grades({"grades": anchored}, snapshot, record)


class RubricClient:
    def __init__(self, config, *, transport=None):
        self.config = dict(config)
        self.base_url = str(config.get("base_url", "")).rstrip("/")
        parts = urlsplit(self.base_url)
        if (
            parts.scheme not in {"http", "https"}
            or not parts.hostname
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise RubricError(
                "Judge base_url must be an HTTP(S) API endpoint without embedded credentials"
            )
        self.model = str(config.get("model", ""))
        if not self.model:
            raise RubricError("Judge model is required")
        self.api_key_env = str(config.get("api_key_env", "HISEARCH_RUBRIC_API_KEY"))
        self.concurrency = int(config.get("concurrency", 16))
        self.retries = int(config.get("retries", 2))
        self.timeout = float(config.get("timeout", 90))
        self.max_tokens = int(config.get("max_tokens", 512))
        self.max_input_chars = int(config.get("max_input_chars", 250000))
        self.evidence_mode = config.get("evidence_mode", "spans")
        if self.evidence_mode not in {"spans"}:
            raise RubricError("Unknown rubric judge evidence mode")
        if (
            self.concurrency < 1
            or self.retries < 0
            or self.timeout <= 0
            or self.max_tokens < 1
            or self.max_input_chars < 100
        ):
            raise RubricError("Invalid rubric client limits")
        self.transport = transport
        self.prompt_version = "hisearch-spans-v1"
        self.signature = {
            "prompt_version": self.prompt_version,
            "base_url": self.base_url,
            "model": self.model,
            "max_tokens": self.max_tokens,
            "disable_thinking": bool(self.config.get("disable_thinking", True)),
        }
        self.memory = {}
        self.usage = {
            "requests": 0,
            "retries": 0,
            "cache_hits": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "errors": 0,
            "latency_seconds": 0.0,
        }

    def _http_client(self):
        secret = os.environ.get(self.api_key_env, "")
        if not secret:
            raise RubricError(
                f"Missing judge credential environment variable {self.api_key_env}"
            )
        return httpx.AsyncClient(
            base_url=self.base_url + "/",
            headers={"Authorization": "Bearer " + secret},
            timeout=self.timeout,
            trust_env=False,
            transport=self.transport,
            limits=httpx.Limits(
                max_connections=self.concurrency,
                max_keepalive_connections=self.concurrency,
            ),
        )

    async def complete(self, kind, system, data, validator=None):
        async with self._http_client() as client:
            return await self._request(client, kind, system, data, validator)

    def _chat_input(self, system, content):
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
        }
        if self.config.get("disable_thinking", True):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        return payload

    async def _request(
        self, client, kind, system, data, validator=None, response_schema=None
    ):
        content = json.dumps(data, ensure_ascii=False, allow_nan=False)
        if len(content) > self.max_input_chars:
            raise RubricError(
                "Judge input exceeds explicit budget; no silent trajectory truncation"
            )
        payload = {
            **self._chat_input(system, content),
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if response_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "rubric_grades",
                    "strict": True,
                    "schema": response_schema,
                },
            }
        key = digest(
            {
                "prompt_version": self.prompt_version,
                "base_url": self.base_url,
                "kind": kind,
                "payload": payload,
            }
        )
        if key in self.memory:
            self.usage["cache_hits"] += 1
            return self.memory[key]
        cache_dir = self.config.get("cache_dir")
        cache_path = Path(cache_dir) / (key + ".json") if cache_dir else None
        if cache_path and cache_path.is_file():
            try:
                value = json.loads(cache_path.read_text())
                value = validator(value) if validator else value
                self.memory[key] = value
                self.usage["cache_hits"] += 1
                return value
            except (OSError, ValueError, TypeError, KeyError):
                pass
        last_error = "unknown_error"
        request_payload = payload
        for attempt in range(self.retries + 1):
            started = time.monotonic()
            status_code = 0
            retryable = True
            try:
                self.usage["requests"] += 1
                self.usage["retries"] += int(attempt > 0)
                response = await client.post("chat/completions", json=request_payload)
                status_code = response.status_code
                if status_code >= 400:
                    retryable = status_code in {408, 429} or status_code >= 500
                    raise RubricError(f"Judge HTTP {status_code}")
                body = response.json()
                usage = body.get("usage") or {}
                self.usage["input_tokens"] += int(usage.get("prompt_tokens", 0))
                self.usage["output_tokens"] += int(usage.get("completion_tokens", 0))
                choice = body["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise RubricError("Judge completion truncated")
                raw = choice["message"]["content"]
                value = json.loads(raw)
                if not isinstance(value, dict):
                    raise RubricError("Judge completion is not an object")
                parsed = validator(value) if validator else value
                self.memory[key] = parsed
                if cache_path:
                    atomic_json(cache_path, value)
                self._audit(
                    {
                        "kind": kind,
                        "request_hash": key,
                        "attempt": attempt,
                        "status_code": status_code,
                        "ok": True,
                        "usage": usage,
                    }
                )
                return parsed
            except (
                httpx.HTTPError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
            ) as exc:
                last_error = (
                    str(exc) if isinstance(exc, RubricError) else type(exc).__name__
                )
                self.usage["errors"] += 1
                self._audit(
                    {
                        "kind": kind,
                        "request_hash": key,
                        "attempt": attempt,
                        "status_code": status_code,
                        "ok": False,
                        "error": last_error,
                    }
                )
                if not retryable:
                    break
                if (
                    kind == "grade"
                    and status_code == 200
                    and response_schema is not None
                ):
                    correction = (
                        "\nThe previous output failed validation. For a clear pass or fail, choose "
                        "one or two span IDs that appear in the supplied events. If you cannot find "
                        "support in the supplied text, return uncertain with an empty evidence list."
                    )
                    request_payload = {
                        **payload,
                        "messages": [
                            {"role": "system", "content": system + correction},
                            payload["messages"][1],
                        ],
                    }
            finally:
                self.usage["latency_seconds"] += time.monotonic() - started
        raise RubricError("Rubric request failed: " + last_error)

    def _audit(self, value):
        path = self.config.get("audit_path")
        if path:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"
                )

    @asynccontextmanager
    async def grade_session(self, snapshot):
        semaphore = asyncio.Semaphore(self.concurrency)
        schema = _span_grade_schema(snapshot)
        async with self._http_client() as client:

            async def grade(record):
                async with semaphore:
                    try:
                        trajectory, citations = _span_input(record)
                        return await self._request(
                            client,
                            "grade",
                            SPAN_GRADE_PROMPT,
                            {"rubric_snapshot": snapshot, "trajectory": trajectory},
                            lambda value: _validate_span_grades(
                                value, snapshot, record, citations
                            ),
                            response_schema=schema,
                        )
                    except RubricError:
                        return None

            yield grade

    async def grade_many(self, snapshot, records):
        async with self.grade_session(snapshot) as grade:
            return await asyncio.gather(*(grade(record) for record in records))
