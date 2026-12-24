# Modified for HiSearch; see NOTICE.
"""DaemonClient — duck-typed substitute for ShardedSearchEngine that proxies
requests to a daemon over a Unix socket.

tools.py passes either an in-process ShardedSearchEngine or a DaemonClient as
the `engine` kwarg; both expose the same `.execute(command, env=None)` API,
so the call site in tools.run_tool is identical for both backends.
"""
from __future__ import annotations

import os
import socket
import threading
import time
from errno import EAGAIN, ECONNREFUSED, ENOENT
from typing import Optional

from .engine import EngineStats


class DaemonClient:
    """Connect to a search daemon. Each .execute() opens a fresh connection
    (Unix-socket connect is ~50µs — negligible vs the engine call latency).

    Why per-call connects instead of a pool: the eval uses many worker
    threads in parallel; a connection pool would need synchronization and
    bounded-pool eviction. Per-call is dead-simple and the overhead is
    well below the noise floor of a tool call.
    """

    def __init__(self, socket_path: str, timeout: float = 65.0):
        if not os.path.exists(socket_path):
            raise FileNotFoundError(
                f"search daemon socket not found at {socket_path}. "
                f"Either the daemon isn't running, or the path is wrong. "
                f"Launch via scripts/evaluate.sh (which auto-spawns "
                f"a daemon when HISEARCH_SEARCH_ENGINE=daemon)."
            )
        self._socket_path = socket_path
        self._timeout = timeout
        self._stats = threading.local()
        # Fail-fast while tolerating a briefly saturated Unix-socket backlog.
        from .daemon import recv_msg, send_msg

        with self._connect(timeout=2.0) as probe:
            probe.settimeout(2.0)
            send_msg(probe, {"op": "queues"})
            # Older daemons return a normal missing-command error here.
            info = recv_msg(probe) or {}
            self.split_queues = info.get("split", False)
            self.pressure = info.get("pressure")
            self.corpus = info.get("corpus")

    def uses_gpu_queue(self, command: str) -> bool:
        """Advisory routing only. The daemon independently validates and plans."""
        if not self.split_queues:
            return False
        from .gpu_index import compile_query
        from .restricted import compile_pipeline

        try:
            _, commands = compile_pipeline(command)
        except ValueError:
            return False
        # Only bounded GPU-only searches get the reserved ingress. Bare
        # filters can overflow and mixed pipelines can need a CPU suffix.
        return commands[-1][0] in ("head", "wc") and compile_query(commands) is not None

    @property
    def last_stats(self) -> EngineStats:
        return getattr(self._stats, "last", EngineStats())

    @last_stats.setter
    def last_stats(self, stats: EngineStats) -> None:
        self._stats.last = stats

    @property
    def n_shards(self) -> int:
        # Client doesn't know the daemon's shard count without a round-trip
        # to a metadata endpoint (not implemented; not needed by callers).
        return 0

    def describe(self) -> str:
        return f"DaemonClient(socket={self._socket_path!r})"

    def _connect(self, timeout: Optional[float] = None, *, cpu: bool = False) -> socket.socket:
        deadline = time.monotonic() + (self._timeout if timeout is None else timeout)
        last_error: Optional[OSError] = None
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            remaining = max(0.01, deadline - time.monotonic())
            sock.settimeout(min(1.0, remaining))
            try:
                sock.connect(self._socket_path + ".cpu" if cpu else self._socket_path)
                return sock
            except OSError as exc:
                sock.close()
                last_error = exc
                if exc.errno not in (EAGAIN, ECONNREFUSED, ENOENT):
                    break
                if time.monotonic() >= deadline:
                    break
                time.sleep(0.01)
        raise ConnectionError(
            f"search daemon socket {self._socket_path} could not be connected: "
            f"{last_error}. Is the daemon healthy?"
        )

    def execute(self, command: str, env: Optional[dict] = None
                ) -> tuple[str, int]:
        from .daemon import recv_msg, send_msg

        expires = time.monotonic() + self._timeout
        try:
            connect_budget = min(.25, self._timeout) if self.pressure else self._timeout
            sock = self._connect(timeout=connect_budget,
                                 cpu=self.split_queues and not self.uses_gpu_queue(command))
        except ConnectionError:
            if not self.pressure:
                raise
            self.last_stats = EngineStats(strategy="busy", fallback_reason="listener_unavailable")
            return "", -3
        sock.settimeout(max(0.001, expires - time.monotonic()))
        try:
            # Only ship env vars that DIFFER from the daemon's environment
            # (or are missing from os.environ). Shipping all of os.environ
            # on every call wastes bytes and could leak credentials to a log.
            env_overrides = None
            if env:
                env_overrides = {
                    k: v for k, v in env.items()
                    if os.environ.get(k) != v
                }
                if not env_overrides:
                    env_overrides = None
            # Unix-domain peers share the host monotonic clock. Expired
            # backlog requests must not start new scans after the client left.
            send_msg(sock, {"command": command, "env_overrides": env_overrides,
                            "deadline": expires})
            resp = recv_msg(sock)
            if resp is None:
                # Daemon closed without sending a reply.
                self.last_stats = EngineStats(
                    strategy="error", fallback_reason="daemon closed connection"
                )
                return "", -1
            self.last_stats = EngineStats(
                strategy=resp.get("strategy", ""),
                n_shards_used=0,  # daemon-side info; not surfaced over the wire
                fallback_reason=resp.get("fallback_reason", ""),
                duration_s=float(resp.get("duration_s", 0.0)),
                queue_s=float(resp.get("queue_s", 0.0)),
                cpu_queue_s=float(resp.get("cpu_queue_s", 0.0)),
                gpu_queue_s=float(resp.get("gpu_queue_s", 0.0)),
                literal_index=bool(resp.get("literal_index", False)),
                gpu_index=bool(resp.get("gpu_index", False)),
                cache_status=resp.get("cache_status", "disabled"),
                first_stage_cache_status=resp.get("first_stage_cache_status", "disabled"),
            )
            return resp.get("stdout", ""), int(resp.get("returncode", -1))
        except (ConnectionError, socket.timeout):
            if self.pressure:
                self.last_stats = EngineStats(strategy="busy", fallback_reason="listener_unavailable")
                return "", -3
            self.last_stats = EngineStats(
                strategy="error", fallback_reason="client socket timeout"
            )
            return "", -1
        finally:
            try:
                sock.close()
            except OSError:
                pass
