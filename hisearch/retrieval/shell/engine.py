# Modified for HiSearch; see NOTICE.
"""ShardedSearchEngine — public entry point.

Construct once at eval start, then call .execute(command) per tool invocation.
Thread-safe (state is read-only after init).
"""
from __future__ import annotations

import json
import logging
import queue
from contextlib import contextmanager
import os
from pathlib import Path
from .restricted import JAIL, check_runtime, compile_pipeline
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Optional

from .literal_index import LiteralIndex, missing_file_key
from .pipeline import Plan, Strategy, classify, parse_pipeline
from .runners import STRATEGY_DISPATCH
from .subprocesses import OUTPUT_TRUNCATION_MARKER, bound_output, run_pipeline

logger = logging.getLogger(__name__)

# The model writes the logical name; we expand to the actual filename in
# tools.run_tool before reaching the engine. Either name may appear in the
# command at the engine boundary, so the engine must recognize both.
_KNOWN_CORPUS_TOKENS = ("wiki_corpus.jsonl", "corpus.jsonl")


@dataclass
class EngineStats:
    """Per-call telemetry. Caller can read these via .stats after .execute."""
    strategy: str = ""
    n_shards_used: int = 0
    fallback_reason: str = ""
    duration_s: float = 0.0
    cache_status: str = "disabled"
    first_stage_cache_status: str = "disabled"
    queue_s: float = 0.0
    literal_index: bool = False
    gpu_index: bool = False
    cpu_queue_s: float = 0.0
    gpu_queue_s: float = 0.0


class ShardedSearchEngine:
    """Fan a parallel-safe pipeline across N shards; fall back to single-file
    execution for anything the classifier doesn't recognize.

    Args:
        shard_dir: directory containing `shard_NN` files. Must also contain
            `manifest.json` written by `sharder.py` describing the shard set.
        fallback_corpus_file: absolute path to the un-sharded corpus file.
            Used for FALLBACK strategy. Must exist (validated at init).
        timeout: per-call timeout in seconds (matches inference.tools default).
        log_path: optional jsonl file to append per-call telemetry to.
    """

    def __init__(
        self,
        *,
        shard_dir: str,
        fallback_corpus_file: str,
        timeout: float = 60.0,
        log_path: Optional[str] = None,
        shard_workers: int = 4,
        empty_stdin_without_corpus: bool = False,
    ):
        if not os.path.isdir(shard_dir):
            raise FileNotFoundError(f"shard_dir does not exist: {shard_dir}")
        if not os.path.isfile(fallback_corpus_file):
            raise FileNotFoundError(f"fallback corpus missing: {fallback_corpus_file}")

        manifest_path = os.path.join(shard_dir, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(
                f"manifest.json missing in {shard_dir}. "
                f"Build shards via: python -m hisearch.retrieval.shell.sharder "
                f"--src {fallback_corpus_file} --dst {shard_dir} --n <N>"
            )
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        n_shards = int(manifest["n_shards"])
        shard_names = manifest["shards"]
        if len(shard_names) != n_shards:
            raise ValueError(f"manifest n_shards={n_shards} != len(shards)={len(shard_names)}")

        if JAIL in os.environ:
            jail = Path(os.environ[JAIL])
            check_runtime(jail)
            corpus = jail.parent / "corpus"
            if (Path(fallback_corpus_file) != corpus / "wiki_corpus.jsonl"
                    or Path(shard_dir) != corpus / ".hisearch_shards_32"
                    or shard_names != [f"shard_{i:02d}" for i in range(32)]
                    or any(p.resolve() != p or not p.is_file() for p in
                           [Path(fallback_corpus_file), *(Path(shard_dir) / f for f in shard_names)])):
                raise ValueError("restricted search requires the verified local corpus and shards")
        shard_files = [os.path.join(shard_dir, name) for name in shard_names]
        for sf in shard_files:
            if not os.path.isfile(sf):
                raise FileNotFoundError(f"shard listed in manifest is missing: {sf}")

        if shard_workers < 1 or n_shards < 1:
            raise ValueError("shard_workers and n_shards must be positive")
        self.shard_workers = min(n_shards, shard_workers)
        self.literal_index: LiteralIndex | None = None
        self.gpu_index = None
        self._shard_files = shard_files
        self._n_shards = n_shards
        self._fallback_corpus_file = fallback_corpus_file
        self._fallback_dir = os.path.dirname(fallback_corpus_file)
        self._fallback_basename = os.path.basename(fallback_corpus_file)
        self._empty_stdin_without_corpus = empty_stdin_without_corpus
        self._timeout = timeout
        self._log_path = log_path
        self._stats_local = threading.local()
        self._log_lock = threading.Lock()
        self._log_queue = None

    @property
    def n_shards(self) -> int:
        return self._n_shards

    @property
    def shard_files(self) -> list[str]:
        return list(self._shard_files)

    @property
    def timeout(self) -> float:
        return self._timeout

    @property
    def last_stats(self) -> EngineStats:
        return getattr(self._stats_local, "last_stats", EngineStats())

    @last_stats.setter
    def last_stats(self, stats: EngineStats) -> None:
        self._stats_local.last_stats = stats

    def classify_command(self, command: str) -> tuple[str | None, Plan | None]:
        """Return the corpus token and parsed plan used by ``execute``."""
        corpus_token = next((token for token in _KNOWN_CORPUS_TOKENS if token in command), None)
        if corpus_token is None:
            return None, None
        try:
            stages = parse_pipeline(command)
        except ValueError:
            return corpus_token, None
        return corpus_token, classify(stages)

    def indexed_file_key(self, command: str) -> str | None:
        if self.literal_index is None:
            return None
        return missing_file_key(command, self._fallback_corpus_file)

    def describe(self) -> str:
        return (f"ShardedSearchEngine(n_shards={self._n_shards}, "
                f"shard_workers={self.shard_workers}, literal_index={self.literal_index is not None}, "
                f"shard_dir={os.path.dirname(self._shard_files[0])!r}, "
                f"fallback={self._fallback_corpus_file!r})")

    def build_literal_index(self, budget: int) -> None:
        """Optional daemon startup optimization. Retain the bounded rg path on failure."""
        if budget > 0:
            try:
                self.literal_index = LiteralIndex(self._shard_files, budget, min(4, self.shard_workers))
            except (MemoryError, OSError, ValueError, subprocess.SubprocessError) as exc:
                logger.warning("literal index unavailable, using bounded shard scans: %s", exc)

    def build_gpu_index(self, devices: list[int]) -> None:
        """Explicit opt-in. Do not silently start the CPU-only daemon on errors."""
        from .gpu_index import GpuIndex

        if JAIL not in os.environ or self.literal_index is None:
            raise ValueError("GPU search requires the restricted daemon and a built literal index")
        if self.gpu_index is not None:
            raise RuntimeError("GPU index already initialized")
        self.gpu_index = GpuIndex(self.literal_index, devices)
        logger.info("GPU index ready on %s, allocated bytes %s", devices, self.gpu_index.device_bytes)

    def warm_cache(self, chunk_size: int = 8 << 20) -> int:
        """Read every shard once so the first query starts warm.

        The data is not retained by Python; the operating-system page cache
        retains it for subsequent ripgrep memory maps. Returns bytes read.
        """
        total = 0
        for shard_file in self._shard_files:
            with open(shard_file, "rb") as handle:
                while True:
                    block = handle.read(chunk_size)
                    if not block:
                        break
                    total += len(block)
        return total

    # -----------------------------------------------------------------------

    def execute(self, command: str, env: Optional[dict] = None, *, record: bool = True,
                timeout: float | None = None) -> tuple[str, int]:
        """Run `command`. Returns (stdout, returncode).

        The returncode follows the same convention `subprocess.run` would
        produce on the un-sharded path (0 = success; non-zero = error or no
        matches for rg-style pipelines).
        """
        if JAIL in os.environ:
            compile_pipeline(command)
        timeout = self._timeout if timeout is None else timeout
        # Identify which corpus token appears in the command. If neither
        # appears (e.g. model issued `ls` without referencing the corpus), we
        # have nothing to shard — fall back.
        corpus_token = None
        for tok in _KNOWN_CORPUS_TOKENS:
            if tok in command:
                corpus_token = tok
                break
        if corpus_token is None:
            return self._run_fallback(command, env, "no corpus token in command", record=record, timeout=timeout)

        # Parse + classify.
        try:
            stages = parse_pipeline(command)
        except ValueError as exc:
            # Parse failure: the validator upstream of us should already have
            # caught this. Defensive fallback so the engine never crashes.
            return self._run_fallback(command, env, f"parse error: {exc}", record=record, timeout=timeout)
        plan = classify(stages)

        if plan.strategy == Strategy.FALLBACK:
            return self._run_fallback(command, env, plan.fallback_reason, record=record, timeout=timeout)

        runner = STRATEGY_DISPATCH[plan.strategy]
        started = time.monotonic()
        try:
            stdout, rc = runner(
                plan,
                shard_files=self._shard_files,
                corpus_token=corpus_token,
                timeout=timeout,
                env=env,
                workers=self.shard_workers,
            )
        except subprocess.TimeoutExpired:
            stdout, rc = "", -1
        stdout = bound_output(stdout)
        duration_s = time.monotonic() - started
        self.last_stats = EngineStats(
            strategy=plan.strategy.value,
            n_shards_used=self._n_shards,
            duration_s=duration_s,
        )
        if record:
            self._log(command, plan.strategy.value, rc, fallback_reason="", duration_s=duration_s)
        return stdout, rc

    # -----------------------------------------------------------------------

    def _run_fallback(self, command: str, env: Optional[dict], reason: str, *, record: bool, timeout: float
                      ) -> tuple[str, int]:
        """Execute against the single corpus file (same path as today).

        The command references `corpus.jsonl` or `wiki_corpus.jsonl` by name;
        we cwd into the directory holding the fallback file and substitute
        the logical name → actual basename, matching inference.tools behavior.
        """
        # RL already expands corpus.jsonl to wiki_corpus.jsonl before dispatch.
        token = next((t for t in _KNOWN_CORPUS_TOKENS if t in command), None)
        cmd = command if JAIL in os.environ or not token else command.replace(token, self._fallback_basename)
        started = time.monotonic()
        try:
            proc = run_pipeline(
                cmd,
                cwd=self._fallback_dir,
                # rg may walk cwd when stdin is /dev/null. An empty pipe
                # gives a missing operand EOF and still runs downstream stages.
                input=b"" if token is None and self._empty_stdin_without_corpus else None,
                timeout=timeout, env=env,
            )
            stdout, rc = proc.stdout or "", proc.returncode
            if proc.truncated:
                stdout += OUTPUT_TRUNCATION_MARKER
        except subprocess.TimeoutExpired:
            stdout, rc = f"[command timed out after {self._timeout}s]", -1

        self.last_stats = EngineStats(
            strategy=Strategy.FALLBACK.value,
            n_shards_used=0,
            fallback_reason=reason,
            duration_s=time.monotonic() - started,
        )
        if record:
            self._log(
                command,
                Strategy.FALLBACK.value,
                rc,
                fallback_reason=reason,
                duration_s=self.last_stats.duration_s,
            )
        return stdout, rc

    def record_query(self, command: str, returncode: int, stats: EngineStats) -> None:
        self._log(
            command,
            stats.strategy,
            returncode,
            fallback_reason=stats.fallback_reason,
            duration_s=stats.duration_s,
            cache_status=stats.cache_status,
            first_stage_cache_status=stats.first_stage_cache_status,
            queue_s=stats.queue_s,
            literal_index=stats.literal_index,
            gpu_index=stats.gpu_index,
            cpu_queue_s=stats.cpu_queue_s,
            gpu_queue_s=stats.gpu_queue_s,
        )

    @contextmanager
    def buffered_log(self):
        """One bounded writer for telemetry. A blocked mount must not stall RPCs."""
        if not self._log_path:
            yield
            return
        pending = queue.Queue(maxsize=512)
        self._log_queue = pending
        stop = threading.Event()

        def writer():
            while not stop.is_set() or not pending.empty():
                try:
                    row = pending.get(timeout=.1)
                except queue.Empty:
                    continue
                try:
                    with open(self._log_path, "a", encoding="utf-8") as f:
                        f.write(row)
                except OSError:
                    pass

        thread = threading.Thread(target=writer, name="search-telemetry", daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=1)

    def _log(
        self,
        command: str,
        strategy: str,
        rc: int,
        fallback_reason: str,
        duration_s: float,
        cache_status: str = "disabled",
        first_stage_cache_status: str = "disabled",
        queue_s: float = 0.0,
        literal_index: bool = False,
        gpu_index: bool = False,
        cpu_queue_s: float = 0.0,
        gpu_queue_s: float = 0.0,
    ) -> None:
        if not self._log_path:
            return
        try:
            row = json.dumps({
                "command": command,
                "end_unix": time.time(),
                "isolated": JAIL in os.environ,
                "strategy": strategy,
                "n_shards": self._n_shards if strategy != Strategy.FALLBACK.value else 0,
                "returncode": rc,
                "fallback_reason": fallback_reason,
                "duration_s": duration_s,
                "cache_status": cache_status,
                "first_stage_cache_status": first_stage_cache_status,
                "queue_s": queue_s,
                "literal_index": literal_index,
                "gpu_index": gpu_index,
                "cpu_queue_s": cpu_queue_s,
                "gpu_queue_s": gpu_queue_s,
            }, ensure_ascii=False) + "\n"
            if self._log_queue is not None:
                try:
                    self._log_queue.put_nowait(row)
                except queue.Full:
                    pass  # telemetry is best effort even during a storage outage
                return
            with self._log_lock:
                with open(self._log_path, "a", encoding="utf-8") as f:
                    f.write(row)
        except OSError:
            # Logging is best-effort; never let it crash the eval.
            pass
