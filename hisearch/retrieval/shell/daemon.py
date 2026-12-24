# Modified for HiSearch; see NOTICE.
"""Long-running search-engine daemon.

Holds one ShardedSearchEngine in-process; accepts shell-command requests over
a Unix domain socket; returns results in the same shape the in-proc engine
produces. It coalesces identical concurrent requests, caches complete results,
and shares bounded first-stage scans across multi-filter pipelines. A
configurable query-level concurrency cap prevents cache misses from multiplying
into an unbounded number of rg processes.

Broad first-stage outputs automatically fall back to the original sharded
pipeline. This keeps memory bounded while preserving byte-equivalent results.

Protocol: length-prefixed JSON, both directions.
    <8-byte big-endian uint64 length><utf-8 JSON body>

Request body:
    {"command": str, "env_overrides": dict | None, "deadline": float | None}
Response body:
    {"stdout": str, "returncode": int, "strategy": str,
     "fallback_reason": str, "cache_status": str,
     "first_stage_cache_status": str, "queue_s": float, "literal_index": bool,
     "gpu_index": bool}

Launch standalone:
    python -m hisearch.retrieval.shell.daemon \\
        --socket /tmp/search.sock \\
        --shard_dir /scratch/.../shards_16 \\
        --corpus /scratch/.../wiki_corpus.jsonl

Or auto-spawned by scripts/evaluate.sh.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from .restricted import JAIL, compile_pipeline
import signal
import socket
import socketserver
import struct
import sys
import threading
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Optional

from .cache import SingleFlightLRU
from .pressure import BUSY, PressureGuard, Unavailable
from .engine import EngineStats, ShardedSearchEngine
from .pipeline import Plan, Strategy, parse_pipeline
from .runners import BoundedPrefixResult, run_first_stage_bounded, run_stages_on_text
from .subprocesses import OUTPUT_TRUNCATION_MARKER, bound_output

logger = logging.getLogger(__name__)

# Wire-protocol: 8-byte unsigned big-endian length prefix + utf-8 JSON body.
_LEN_FMT = "!Q"
_LEN_SIZE = struct.calcsize(_LEN_FMT)


# ---------------------------------------------------------------------------
# Wire helpers (used by both daemon and client)
# ---------------------------------------------------------------------------

def send_msg(sock: socket.socket, payload: dict) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(_LEN_FMT, len(body)))
    sock.sendall(body)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed mid-message")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock: socket.socket) -> Optional[dict]:
    """Read one length-prefixed JSON message. Returns None on clean EOF."""
    try:
        header = sock.recv(_LEN_SIZE, socket.MSG_WAITALL)
    except (ConnectionError, OSError):
        return None
    if len(header) == 0:
        return None
    if len(header) < _LEN_SIZE:
        # Partial header → finish with the exact-read helper.
        header = bytes(header) + _recv_exact(sock, _LEN_SIZE - len(header))
    (length,) = struct.unpack(_LEN_FMT, header)
    body = _recv_exact(sock, length)
    return json.loads(body.decode("utf-8"))


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SearchValue:
    stdout: str
    returncode: int
    strategy: str
    fallback_reason: str = ""
    first_stage_cache_status: str = "not_eligible"
    literal_index: bool = False
    gpu_index: bool = False


class SearchCoordinator:
    """Two-level cache and single-flight coordinator for daemon queries."""

    def __init__(
        self,
        engine: ShardedSearchEngine,
        query_slots: threading.BoundedSemaphore,
        *,
        result_cache_bytes: int,
        first_stage_cache_bytes: int,
        first_stage_max_entry_bytes: int,
        cpu_max_inflight: int = 4,
        guard: PressureGuard | None = None,
    ) -> None:
        self.guard = guard
        self.engine = engine
        if cpu_max_inflight < 1:
            raise ValueError("cpu_max_inflight must be positive")
        self.query_slots = query_slots  # GPU or original CPU-only limit
        self.cpu_slots = threading.BoundedSemaphore(cpu_max_inflight)
        self.first_stage_max_entry_bytes = min(first_stage_cache_bytes, first_stage_max_entry_bytes)
        self.result_cache = SingleFlightLRU[_SearchValue](
            result_cache_bytes,
            lambda value: sys.getsizeof(value.stdout) + 512,
            key_weight_fn=self._key_bytes,
        )
        self.first_stage_cache = SingleFlightLRU[BoundedPrefixResult](
            first_stage_cache_bytes,
            lambda value: sys.getsizeof(value.stdout) + 512,
            key_weight_fn=self._key_bytes,
        )
        self._request_count = 0
        self._count_lock = threading.Lock()

    @staticmethod
    def _key_bytes(key) -> int:
        command, environment = key[:2]
        return sys.getsizeof(command) + sum(
            sys.getsizeof(k) + sys.getsizeof(v) + 64 for k, v in environment
        )

    @staticmethod
    def _environment_key(env_overrides: dict | None) -> tuple[tuple[str, str], ...]:
        if not env_overrides:
            return ()
        return tuple(sorted((str(key), str(value)) for key, value in env_overrides.items()))

    @staticmethod
    def _normalize_first_stage(stage_text: str, corpus_token: str) -> str:
        return stage_text.replace(corpus_token, "{CORPUS}")

    def execute(
        self,
        command: str,
        env: dict | None,
        env_overrides: dict | None,
        deadline: float | None = None,
    ) -> tuple[_SearchValue, EngineStats]:
        started = time.monotonic()
        try:
            if self.guard:
                self.guard.check()
            return self._dispatch(command, env, env_overrides, deadline, started)
        except Unavailable as exc:
            reason = str(exc)
            self.guard.rejected(reason)
            # No cache, synchronous filesystem writes or per-rejection log storm.
            stats = EngineStats(strategy="busy", fallback_reason=reason,
                                duration_s=time.monotonic() - started)
            return _SearchValue("", BUSY, "busy", reason), stats

    def _dispatch(self, command, env, env_overrides, deadline, started):
        commands = None
        if JAIL in os.environ:
            try:
                _, commands = compile_pipeline(command)
            except ValueError as exc:
                stats = EngineStats(strategy="rejected", fallback_reason=str(exc), duration_s=time.monotonic()-started)
                self.engine.record_query(command, -2, stats)
                return _SearchValue("", -2, "rejected", str(exc)), stats
            env = env_overrides = None
        query = None
        end = 0
        if commands is not None and self.engine.gpu_index is not None:
            from .gpu_index import compile_query
            end = next((i + 1 for i, cmd in enumerate(commands) if cmd[0] == "head"), len(commands))
            query = compile_query(commands[:end])
        pure_gpu = query is not None and end == len(commands) and commands[-1][0] in ("head", "wc")
        with self.guard.request(not pure_gpu) if self.guard else nullcontext() as epoch:
            return self._execute(command, env, env_overrides, deadline, started, commands, query, end, epoch)

    def _execute(self, command, env, env_overrides, deadline, started, commands, query, end, epoch):
        environment_key = self._environment_key(env_overrides)
        file_key = None if JAIL in os.environ else self.engine.indexed_file_key(command)
        # Prefixed lines cannot share a result with ordinary single-file rg.
        cache_key = (file_key, environment_key, True) if file_key else (command, environment_key)

        queue_s = 0.0
        expires = started + self.engine.timeout
        if deadline is not None:
            expires = min(deadline, expires)

        waits = {"gpu": 0.0, "cpu": 0.0}

        @contextmanager
        def admission(lane):
            nonlocal queue_s
            slots = self.cpu_slots if lane == "cpu" and self.engine.gpu_index is not None else self.query_slots
            before = time.monotonic()
            acquired = False
            while not acquired:
                if self.guard:
                    self.guard.check(epoch)
                left = expires - time.monotonic()
                if left <= 0:
                    break
                acquired = slots.acquire(timeout=min(.05, left) if self.guard else left)
            try:
                now = time.monotonic()
                waits[lane] += now - before
                # Preserve initial parsing/admission time. A second wait must
                # exclude GPU execution, even if the query later falls back.
                queue_s += now - (before if queue_s else started)
                admitted = acquired and now < expires
                if self.guard:
                    self.guard.check(epoch)
                if admitted and self.guard and lane == "cpu":
                    with self.guard.running_cpu(epoch):
                        yield True
                        self.guard.check(epoch)
                else:
                    yield admitted
            finally:
                if acquired:
                    slots.release()

        def produce():
            if query is not None:
                with admission("gpu") as admitted:
                    if not admitted:
                        return _SearchValue("", -1, "timeout", "GPU queue deadline"), False
                    stdout, rc = self.engine.gpu_index.search(query, expires)
                if rc == -1:
                    return _SearchValue("", -1, "timeout", gpu_index=True), False
                if end == len(commands):
                    if commands[-1][0] not in ("rg", "grep"):
                        strategy = "head" if query.limit else "count"
                        return _SearchValue(stdout, rc, strategy, gpu_index=True), True
                    # A full bare prefix may have further rows beyond it.
                    if stdout.count("\n") < query.limit or stdout.endswith(OUTPUT_TRUNCATION_MARKER):
                        return _SearchValue(stdout, 0 if stdout else 1, "concat", gpu_index=True), True
                elif not stdout.endswith(OUTPUT_TRUNCATION_MARKER):
                    # Never wait for a CPU slot while holding the GPU slot.
                    with admission("cpu") as admitted:
                        if not admitted:
                            return _SearchValue("", -1, "timeout", "CPU suffix queue deadline", gpu_index=True), False
                        text, rc = run_stages_on_text(
                            parse_pipeline(command)[end:], stdout.encode("ascii"),
                            timeout=expires - time.monotonic(), env=None,
                        )
                        return _SearchValue(bound_output(text), rc, "gpu_prefix", gpu_index=True), rc != -1
                # Re-run the original pipeline on incomplete prefixes.

            with admission("cpu") as admitted:
                if not admitted:
                    return _SearchValue("", -1, "timeout", "CPU queue deadline"), False
                if file_key is not None:
                    token, plan = self.engine.classify_command(file_key)
                    if token and plan:
                        result = self.engine.literal_index.search(
                            plan, token, expires - time.monotonic(), with_filename=True
                        )
                        if result is not None:
                            stdout, rc = result
                            return _SearchValue(stdout, rc, plan.strategy.value, literal_index=True), rc != -1
                    # If the index declines the key, only run the original
                    # command and never cache its output under another name.
                    value, _ = self._execute_uncached(command, env, environment_key, expires)
                    return value, False
                return self._execute_uncached(command, env, environment_key, expires)

        def check_wait():
            self.guard.check(epoch)
            if time.monotonic() >= expires:
                raise Unavailable("shared_deadline")

        value, cache_status = self.result_cache.get_or_compute(
            cache_key, produce, check_wait if self.guard else None
        )
        first_stage_status = (
            value.first_stage_cache_status if cache_status == "miss" else "not_checked"
        )
        stats = EngineStats(
            strategy=value.strategy,
            n_shards_used=self.engine.n_shards,
            fallback_reason=value.fallback_reason,
            duration_s=time.monotonic() - started,
            cache_status=cache_status,
            first_stage_cache_status=first_stage_status,
            queue_s=queue_s,
            cpu_queue_s=waits["cpu"],
            gpu_queue_s=waits["gpu"],
            literal_index=value.literal_index and cache_status == "miss",
            gpu_index=value.gpu_index and cache_status == "miss",
        )
        self.engine.record_query(command, value.returncode, stats)
        self._maybe_log_cache_stats()
        return value, stats

    def _execute_uncached(
        self,
        command: str,
        env: dict | None,
        environment_key: tuple[tuple[str, str], ...],
        deadline: float,
    ) -> tuple[_SearchValue, bool]:
        corpus_token, raw_plan = self.engine.classify_command(command)
        plan = raw_plan if isinstance(raw_plan, Plan) else None
        if self.engine.literal_index is not None and plan and corpus_token:
            result = self.engine.literal_index.search(plan, corpus_token, deadline - time.monotonic())
            if result is not None:
                stdout, rc = result
                return _SearchValue(stdout, rc, plan.strategy.value, literal_index=True), rc != -1
        if (
            corpus_token is not None
            and plan is not None
            and plan.strategy == Strategy.HEAD
            and len(plan.stages) >= 3
            and self.first_stage_max_entry_bytes > 0
        ):
            first_stage_key = (
                self._normalize_first_stage(plan.stages[0].raw, corpus_token),
                environment_key,
            )
            prefix, first_stage_status = self.first_stage_cache.get_or_compute(
                first_stage_key,
                lambda: self._scan_first_stage(plan, corpus_token, env, deadline),
                self.guard.check if self.guard else None,
            )
            if prefix.returncode == -1 or time.monotonic() >= deadline:
                return _SearchValue("", -1, plan.strategy.value, first_stage_cache_status="timeout"), False
            if not prefix.overflow:
                stdout, returncode = run_stages_on_text(
                    plan.stages[1:],
                    prefix.stdout,
                    timeout=deadline - time.monotonic(),
                    env=env,
                )
                value = _SearchValue(
                    stdout=bound_output(stdout),
                    returncode=returncode,
                    strategy=plan.strategy.value,
                    first_stage_cache_status=first_stage_status,
                )
                return value, returncode != -1
            first_stage_status += "_too_large"
        else:
            first_stage_status = "not_eligible"

        stdout, returncode = self.engine.execute(
            command, env=env, record=False, timeout=deadline - time.monotonic(),
        )
        engine_stats = self.engine.last_stats
        value = _SearchValue(
            stdout=bound_output(stdout),
            returncode=returncode,
            strategy=engine_stats.strategy,
            fallback_reason=engine_stats.fallback_reason,
            first_stage_cache_status=first_stage_status,
        )
        return value, returncode != -1

    def _scan_first_stage(
        self,
        plan: Plan,
        corpus_token: str,
        env: dict | None,
        deadline: float,
    ) -> tuple[BoundedPrefixResult, bool]:
        if self.engine.literal_index is not None:
            indexed = self.engine.literal_index.first_stage(
                plan.stages[0], corpus_token, deadline, self.first_stage_max_entry_bytes, self.engine.n_shards,
            )
            if indexed is not None:
                return indexed, indexed.returncode != -1
        result = run_first_stage_bounded(
            plan.stages[0],
            shard_files=self.engine.shard_files,
            corpus_token=corpus_token,
            timeout=deadline - time.monotonic(),
            env=env,
            max_bytes=self.first_stage_max_entry_bytes,
            workers=self.engine.shard_workers,
        )
        cacheable = result.overflow or result.returncode != -1
        return result, cacheable

    def _maybe_log_cache_stats(self) -> None:
        with self._count_lock:
            self._request_count += 1
            request_count = self._request_count
        if request_count % 1000 != 0:
            return
        logger.info(
            "cache stats after %d requests: result=%s first_stage=%s",
            request_count,
            self.result_cache.info(),
            self.first_stage_cache.info(),
        )


class _Handler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        sock: socket.socket = self.request
        sock.settimeout(self.server.engine.timeout + 10)
        # Keep the connection open for many requests (typical eval worker
        # reuses the same socket). A dropped peer closes the loop cleanly.
        while True:
            try:
                msg = recv_msg(sock)
            except (json.JSONDecodeError, ConnectionError, OSError) as exc:
                logger.debug(f"daemon: recv failed: {exc}")
                return
            if msg is None:
                return
            if msg == {"op": "queues"}:
                guard = self.server.search.guard
                send_msg(sock, {"split": self.server.split,
                                "pressure": guard.snapshot() if guard else None,
                                "corpus": self.server.engine._fallback_corpus_file if guard else None})
                continue
            cmd = msg.get("command")
            env_overrides = msg.get("env_overrides")  # dict or None
            if not isinstance(cmd, str):
                self._reply_error(sock, "missing or non-string 'command' field")
                continue
            env = None
            if env_overrides and JAIL not in os.environ:
                env = {**os.environ, **env_overrides}
            try:
                value, stats = self.server.search.execute(cmd, env, env_overrides, msg.get("deadline"))
                send_msg(sock, {
                    "stdout": value.stdout,
                    "returncode": value.returncode,
                    "strategy": stats.strategy,
                    "fallback_reason": stats.fallback_reason,
                    "duration_s": stats.duration_s,
                    "queue_s": stats.queue_s,
                    "cpu_queue_s": stats.cpu_queue_s,
                    "gpu_queue_s": stats.gpu_queue_s,
                    "literal_index": stats.literal_index,
                    "gpu_index": stats.gpu_index,
                    "cache_status": stats.cache_status,
                    "first_stage_cache_status": stats.first_stage_cache_status,
                })
            except Exception as exc:
                logger.exception("daemon: engine.execute raised")
                self._reply_error(sock, f"engine error: {type(exc).__name__}: {exc}")

    @staticmethod
    def _reply_error(sock: socket.socket, reason: str) -> None:
        try:
            send_msg(sock, {
                "stdout": "",
                "returncode": -2,
                "strategy": "error",
                "fallback_reason": reason,
            })
        except (OSError, BrokenPipeError):
            pass


class _ThreadedUnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64

    def process_request(self, request, client_address):
        # Leave excess clients on the bounded Unix listen backlog instead of
        # allocating a thread and an in-flight cache entry per connection.
        self._connections.acquire()
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connections.release()

    def __init__(self, server_address: str, RequestHandlerClass, engine,
                 max_inflight_queries: int = 1,
                 result_cache_bytes: int = 512 << 20,
                 first_stage_cache_bytes: int = 2 << 30,
                 first_stage_max_entry_bytes: int = 64 << 20,
                 cpu_max_inflight: int = 4, shared_search=None, guard=None):
        super().__init__(server_address, RequestHandlerClass)
        self.engine = engine
        self.split = shared_search is not None
        if max_inflight_queries < 1:
            raise ValueError("max_inflight_queries must be >= 1")
        self._connections = threading.BoundedSemaphore(max(32, max_inflight_queries))
        if shared_search is not None:
            self.search = shared_search
            self.query_slots = shared_search.query_slots
            return
        self.query_slots = threading.BoundedSemaphore(max_inflight_queries)
        self.search = SearchCoordinator(
            engine,
            self.query_slots,
            cpu_max_inflight=cpu_max_inflight, guard=guard,
            result_cache_bytes=result_cache_bytes,
            first_stage_cache_bytes=first_stage_cache_bytes,
            first_stage_max_entry_bytes=first_stage_max_entry_bytes,
        )


def serve(socket_path: str, engine: ShardedSearchEngine,
          pid_file: Optional[str] = None,
          max_inflight_queries: int = 1,
          result_cache_bytes: int = 512 << 20,
          first_stage_cache_bytes: int = 2 << 30,
          first_stage_max_entry_bytes: int = 64 << 20,
          cpu_max_inflight: int = 4, guard=None) -> _ThreadedUnixServer:
    """Start serving on `socket_path`. Blocks until SIGTERM/SIGINT.

    Returns the server object (for tests that want to call .shutdown() from
    another thread). In production, this function does not return — the
    signal handlers call .shutdown() and then we clean up.
    """
    # If a stale socket file exists (previous crashed run), remove it. Don't
    # touch a socket that's actively in use — bind would fail and we'd notice.
    if os.path.exists(socket_path):
        try:
            os.unlink(socket_path)
        except OSError:
            pass

    server = _ThreadedUnixServer(
        socket_path,
        _Handler,
        engine,
        max_inflight_queries=max_inflight_queries,
        cpu_max_inflight=cpu_max_inflight, guard=guard,
        result_cache_bytes=result_cache_bytes,
        first_stage_cache_bytes=first_stage_cache_bytes,
        first_stage_max_entry_bytes=first_stage_max_entry_bytes,
    )
    # CPU waiters must not consume all connection handlers or the listen
    # backlog on the primary socket. Both listeners share caches and slots.
    cpu_server = None
    try:
        os.chmod(socket_path, 0o600)
        if engine.gpu_index is not None:
            cpu_server = _ThreadedUnixServer(
                socket_path + ".cpu", _Handler, engine, shared_search=server.search,
            )
            os.chmod(cpu_server.server_address, 0o600)
            threading.Thread(target=cpu_server.serve_forever, daemon=True).start()
            server.split = True
            logger.info("isolated admission: GPU=%d CPU=%d", max_inflight_queries, cpu_max_inflight)
    except BaseException:
        for listener in (cpu_server, server):
            if listener is not None:
                listener.server_close()
                os.unlink(listener.server_address)
        raise

    if pid_file:
        try:
            with open(pid_file, "w", encoding="utf-8") as f:
                f.write(f"{os.getpid()}\n")
        except OSError as exc:
            logger.warning(f"daemon: failed to write pid_file {pid_file}: {exc}")

    def _shutdown(signum, _frame) -> None:
        logger.info(f"daemon: signal {signum} received, shutting down")
        # serve_forever's shutdown must run on a non-server thread.
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    logger.info(f"daemon: serving on {socket_path} ({engine.describe()})")
    try:
        server.serve_forever()
    finally:
        if cpu_server is not None:
            cpu_server.shutdown()
            cpu_server.server_close()
            try:
                os.unlink(cpu_server.server_address)
            except FileNotFoundError:
                pass
        server.server_close()
        try:
            os.unlink(socket_path)
        except OSError:
            pass
        if pid_file:
            try:
                os.unlink(pid_file)
            except OSError:
                pass
        logger.info("daemon: stopped")
    return server


def _main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", required=True, help="Unix socket path to bind")
    p.add_argument("--shard_dir", required=True,
                   help="directory containing pre-built shards + manifest.json")
    p.add_argument("--corpus", required=True,
                   help="absolute path to fallback corpus file (e.g. wiki_corpus.jsonl)")
    p.add_argument("--empty-stdin-without-corpus", action="store_true",
                   help="pipe EOF to fallback commands without a corpus token to avoid implicit rg walks")
    p.add_argument("--timeout", type=float, default=60.0,
                   help="query deadline including daemon queue time (seconds)")
    p.add_argument("--engine_log", default=None,
                   help="optional jsonl path for per-call engine telemetry")
    p.add_argument("--pid_file", default=None,
                   help="optional path to write the daemon's PID")
    p.add_argument("--max-inflight-queries", type=int, default=1,
                   help="GPU slots, or CPU slots without a GPU index (default: 1)")
    p.add_argument("--cpu-max-inflight", type=int, default=4,
                   help="independent CPU fallback/suffix slots in GPU mode (default: 4)")
    p.add_argument("--cpu-queue", type=int, default=8, help="extra pending CPU requests including followers")
    p.add_argument("--cpu-cores", type=int, default=8)
    p.add_argument("--memory-mib", type=int, default=49152)
    p.add_argument("--pids-max", type=int, default=256)
    p.add_argument("--read-mib-s", type=int, default=256)
    p.add_argument("--shard-workers", type=int, default=4,
                   help="maximum simultaneous shard pipelines per query")
    p.add_argument("--literal-index-mb", type=int, default=0,
                   help="build a fixed-string index within this MiB budget (0 disables)")
    p.add_argument("--gpu-devices", help="comma-separated CUDA ordinals for restricted GPU search")
    p.add_argument("--result-cache-mb", type=int, default=512,
                   help="LRU capacity for complete command results (default: 512 MiB)")
    p.add_argument("--first-stage-cache-mb", type=int, default=2048,
                   help="LRU capacity for shared first-stage results (default: 2048 MiB)")
    p.add_argument("--first-stage-max-entry-mb", type=int, default=64,
                   help="maximum cached output for one first-stage scan (default: 64 MiB)")
    p.add_argument("--warmup", action="store_true",
                   help="read all shards once before accepting queries")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args()
    if min(args.cpu_max_inflight, args.max_inflight_queries) < 1:
        p.error("both concurrency limits must be positive")

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if JAIL not in os.environ:
        if args.gpu_devices is not None:
            p.error("GPU search requires a protected local runtime")
        return _run(args, None)  # Legacy standalone inference only.

    from . import subprocesses
    from .limits import isolated
    from .local_runtime import validate

    disk = validate(os.environ[JAIL], args.corpus, args.shard_dir)
    slots = args.cpu_max_inflight if args.gpu_devices is not None else args.max_inflight_queries
    if slots > 16 or args.cpu_queue > 32 - slots:
        p.error("protected CPU slots must be <= 16 and slots plus queue <= 32")
    if not 0 < args.timeout:
        p.error("timeout must be positive")
    args.timeout = min(args.timeout, 30)
    args.shard_workers = 1
    # Unwind the private cgroups on termination during index construction too.
    def abort_startup(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, abort_startup)
    with isolated(disk, cpus=args.cpu_cores, memory_mib=args.memory_mib,
                  tasks=args.pids_max, read_mib=args.read_mib_s):
        with PressureGuard(slots, args.cpu_queue) as guard:
            subprocesses.pipeline_guard = guard
            try:
                return _run(args, guard)
            finally:
                subprocesses.pipeline_guard = None


def _run(args, guard):
    engine = ShardedSearchEngine(
        shard_dir=args.shard_dir,
        fallback_corpus_file=args.corpus,
        timeout=args.timeout,
        log_path=args.engine_log,
        shard_workers=args.shard_workers,
        empty_stdin_without_corpus=args.empty_stdin_without_corpus,
    )
    engine.build_literal_index(args.literal_index_mb << 20)
    if args.gpu_devices is not None:
        engine.build_gpu_index([int(device) for device in args.gpu_devices.split(",")])
    if args.warmup and engine.literal_index is None:
        warmed = engine.warm_cache()
        logger.info("warmed %d bytes across %d shards", warmed, engine.n_shards)
    if guard:
        guard.check()
    with engine.buffered_log() if guard else nullcontext():
        serve(
            args.socket,
            engine,
            pid_file=args.pid_file,
            guard=guard,
            max_inflight_queries=args.max_inflight_queries,
            cpu_max_inflight=args.cpu_max_inflight,
            result_cache_bytes=max(0, args.result_cache_mb) << 20,
            first_stage_cache_bytes=max(0, args.first_stage_cache_mb) << 20,
            first_stage_max_entry_bytes=max(0, args.first_stage_max_entry_mb) << 20,
        )
    return 0


if __name__ == "__main__":
    sys.exit(_main())
