"""Constrain only a new search daemon and its descendants, never its launcher."""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)
ROOT = Path("/sys/fs/cgroup")


def settings(v2, device, cpus, memory_mib, tasks, read_mib):
    if not (
        1 <= cpus <= 64
        and 256 <= memory_mib <= 131072
        and 64 <= tasks <= 2048
        and 1 <= read_mib <= 1024
    ):
        raise ValueError("invalid cgroup limits")
    quota = cpus * 100000
    memory, rate = memory_mib << 20, read_mib << 20
    if v2:
        return {
            "": {
                "cpu.max": f"{quota} 100000",
                "memory.max": str(memory),
                "pids.max": str(tasks),
                "io.max": f"{device} rbps={rate}",
            }
        }
    return {
        "cpu": {"cpu.cfs_period_us": "100000", "cpu.cfs_quota_us": str(quota)},
        "memory": {"memory.limit_in_bytes": str(memory)},
        "pids": {"pids.max": str(tasks)},
        "blkio": {"blkio.throttle.read_bps_device": f"{device} {rate}"},
    }


def _parent(controller, pid):
    base = ROOT / controller
    candidates = [base]
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        _, names, rel = row.split(":", 2)
        if controller in names.split(",") and ".." not in Path(rel).parts:
            candidates.append(base / rel.lstrip("/"))
    for parent in candidates:
        if (parent / "cgroup.procs").is_file() and pid in (
            parent / "cgroup.procs"
        ).read_text().splitlines():
            return parent
    raise RuntimeError(f"no delegated current cgroup for {controller}")


def _apply(path, expected):
    # Never create a regular file if a controller is unavailable.
    if not path.is_file():
        raise RuntimeError(f"missing cgroup controller: {path}")
    path.write_text(expected)
    actual = path.read_text().splitlines()
    if path.name == "io.max":
        dev, rate = expected.split()
        ok = any(row.startswith(dev + " ") and rate in row.split() for row in actual)
    else:
        ok = expected in actual
    if not ok:
        raise RuntimeError(f"cgroup setting did not stick: {path}={actual}")


@contextmanager
def isolated(device, *, cpus=8, memory_mib=49152, tasks=256, read_mib=256):
    """Enter before creating worker threads. No edits to parent limits or subtree_control."""
    v2 = (ROOT / "cgroup.controllers").exists()
    config = settings(v2, device, cpus, memory_mib, tasks, read_mib)
    pid = str(os.getpid())
    name = f"hisearch-{pid}-{uuid.uuid4().hex[:10]}"
    created, joined = [], []
    try:
        for controller, limits in config.items():
            group = _parent(controller, pid) / name
            group.mkdir()
            created.append(group)
            for file, value in limits.items():
                _apply(group / file, value)
        for group in created:
            (group / "cgroup.procs").write_text(pid)
            joined.append(group)
            if pid not in (group / "cgroup.procs").read_text().splitlines():
                raise RuntimeError("failed to enter search cgroup")
        log.info("search cgroup verified %s %s", name, config)
        yield name
    finally:
        for group in reversed(joined):
            (group.parent / "cgroup.procs").write_text(pid)
        for group in reversed(created):
            deadline = time.monotonic() + 1
            while True:
                try:
                    group.rmdir()
                    break
                except OSError as exc:
                    if time.monotonic() > deadline:
                        log.warning("cannot remove search cgroup %s: %s", group, exc)
                        break
                    time.sleep(0.05)
