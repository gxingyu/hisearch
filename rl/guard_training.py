"""Run one local training job with resource limits and a scoped emergency stop.

Linux only. The supervisor adopts detached descendants (Ray, shell pipelines).
It never stops unrelated local services, even if they use the same GPUs.
"""

import ctypes
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import psutil

GIB = 1 << 30
INTERVAL = 2
CGROUP = Path("/sys/fs/cgroup/memory")


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def memory():
    vm = psutil.virtual_memory()
    available = vm.available
    # cgroup v1 on this node. Discount only inactive file cache.
    if (CGROUP / "memory.limit_in_bytes").is_file():
        limit = int((CGROUP / "memory.limit_in_bytes").read_text())
        usage = int((CGROUP / "memory.usage_in_bytes").read_text())
        stat = dict(
            line.split() for line in (CGROUP / "memory.stat").read_text().splitlines()
        )
        available = min(available, limit - usage + int(stat["total_inactive_file"]))
    return round(available / GIB, 2), round(vm.available / GIB, 2)


def sample(daemon):
    free, host = memory()
    metrics = dict(
        time=now(),
        headroom_gib=free,
        host_free_gib=host,
        cpu=psutil.cpu_percent(),
        load=os.getloadavg()[0],
        children=0,
        descendants=0,
        anon_gib=0,
        threads=0,
    )
    if daemon is not None:
        try:
            if not daemon.is_running() or daemon.status() == psutil.STATUS_ZOMBIE:
                metrics["daemon_gone"] = True
                return metrics
            status = Path(f"/proc/{daemon.pid}/status").read_text().splitlines()
            values = {
                k: int(v.split()[0])
                for k, v in (line.split(":", 1) for line in status)
                if k in ("RssAnon", "RssFile", "Threads")
            }
            cpu = daemon.cpu_times()
            metrics.update(
                daemon=daemon.pid,
                children=len(daemon.children()),
                descendants=len(daemon.children(recursive=True)),
                threads=values["Threads"],
                anon_gib=round(values["RssAnon"] / 2**20, 3),
                mapped_gib=round(values["RssFile"] / 2**20, 3),
                cpu_seconds=round(
                    cpu.user + cpu.system + cpu.children_user + cpu.children_system, 2
                ),
            )
        except (psutil.NoSuchProcess, FileNotFoundError, ProcessLookupError):
            metrics["daemon_gone"] = True
    return metrics


def stop_reason(m, since, at):
    for condition, reason in (
        (m["headroom_gib"] < 192, "low host or cgroup memory"),
        (m["anon_gib"] >= 8, "DCI anonymous memory"),
        (m["children"] > 16 or m["descendants"] >= 48, "DCI process accumulation"),
        (m["threads"] > 96, "DCI thread accumulation"),
    ):
        if condition:
            return reason
    for condition, duration, reason in (
        (m["descendants"] >= 32, 12, "sustained DCI backlog"),
        (m["cpu"] >= 97, 10, "critical CPU saturation"),
        (m["cpu"] >= 90, 30, "sustained high CPU"),
        (m["load"] >= 115, 30, "sustained run queue pressure"),
        (m.get("daemon_gone"), 10, "unexpected DCI exit"),
    ):
        if not condition:
            since.pop(reason, None)
        elif at - since.setdefault(reason, at) >= duration:
            return reason
    return None


def active_children(root, job):
    # Only reap adopted children. Popen owns the launcher's exit status.
    job.poll()
    alive = []
    for p in root.children(recursive=True):
        try:
            if p.status() == psutil.STATUS_ZOMBIE:
                if p.pid != job.pid and p.ppid() == root.pid:
                    try:
                        os.waitpid(p.pid, os.WNOHANG)
                    except ChildProcessError:
                        pass
            else:
                alive.append(p)
        except psutil.NoSuchProcess:
            pass
    return alive


def cleanup(root, job):
    # psutil verifies process identity before signalling. Rescan after adoption
    # to catch grandchildren created between the snapshot and TERM.
    start = time.monotonic()
    signalled = set()
    while True:
        procs = active_children(root, job)
        if not procs:
            return []
        elapsed = time.monotonic() - start
        for proc in procs:
            try:
                if elapsed >= 6:
                    proc.kill()
                elif proc not in signalled:
                    proc.terminate()
                    signalled.add(proc)
            except psutil.NoSuchProcess:
                pass
        if elapsed >= 14:
            return [p.pid for p in procs]
        time.sleep(0.25)


def supervise(audit, out, command):
    root = psutil.Process()
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise RuntimeError("Cannot adopt the job's descendants")
    local = Path(os.environ["RAY_TMPDIR"])
    stopped = []

    def request_stop(sig, frame):
        stopped.append(f"signal {sig}")

    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, request_stop)
    (audit / "guard.pid").write_text(str(os.getpid()))
    (audit / "started_at").write_text(now() + "\n")
    daemon = None
    since = {}
    reason = None
    rc = 1
    psutil.cpu_percent()
    with (
        (audit / "launch.log").open("xb") as output,
        (local / "resources.jsonl").open("x", buffering=1) as log,
    ):
        job = subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while job.poll() is None:
                if daemon is None and (out / "search_daemon.pid").is_file():
                    pid = (out / "search_daemon.pid").read_text().strip()
                    if pid:
                        daemon = psutil.Process(int(pid))
                        if (
                            root not in daemon.parents()
                            or "inference.parallel_search.daemon"
                            not in daemon.cmdline()
                        ):
                            raise RuntimeError("DCI identity check failed")
                m = sample(daemon)
                reason = stop_reason(m, since, time.monotonic())
                if stopped or (local / "STOP").exists() or (audit / "STOP").exists():
                    reason = stopped[0] if stopped else "manual stop"
                print(json.dumps({**m, "stop": reason}), file=log)
                if reason:
                    break
                if daemon is not None:
                    active_children(root, job)
                try:
                    job.wait(timeout=INTERVAL)
                except subprocess.TimeoutExpired:
                    pass
            rc = 75 if reason else job.returncode
        except BaseException as error:
            reason = f"guard error: {error!r}"
            raise
        finally:
            remaining = cleanup(root, job)
            if remaining:
                rc = 76
            result = dict(
                time=now(),
                reason=reason,
                exit_code=rc,
                launcher=job.poll(),
                remaining=remaining,
            )
            print(json.dumps(result), flush=True)
            (audit / "shutdown.json").write_text(json.dumps(result, indent=2))
            (audit / "exit_code").write_text(str(rc) + "\n")
            (audit / "ended_at").write_text(now() + "\n")
    return rc


if __name__ == "__main__":
    if len(sys.argv) < 5 or sys.argv[3] != "--":
        raise SystemExit("usage: guard_training.py AUDIT OUTPUT -- COMMAND ...")
    sys.exit(supervise(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[4:]))
