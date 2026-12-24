"""Fail closed on host pressure, a missed heartbeat, or stalled CPU searches."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)
BUSY = -3


class Unavailable(RuntimeError):
    """A transient rejection. Never cache or retry it inside search."""


@dataclass(frozen=True)
class Sample:
    load: float
    blocked: int
    iowait: float


class HostSampler:
    def __init__(self):
        self.previous = None

    def __call__(self):
        rows = Path("/proc/stat").read_text().splitlines()
        ticks = list(map(int, rows[0].split()[1:9]))
        blocked = int(
            next(r.split()[1] for r in rows if r.startswith("procs_blocked "))
        )
        total, wait = sum(ticks), ticks[4]
        ratio = 0.0
        if self.previous:
            prev_total, prev_wait = self.previous
            ratio = max(0, wait - prev_wait) / max(1, total - prev_total)
        self.previous = total, wait
        return Sample(os.getloadavg()[0], blocked, ratio)


class PressureGuard:
    """A single circuit for both listeners. Never hold the lock across I/O."""

    interval = 0.2
    stale = 1.0
    recovery = 5.0
    stall = 2.0

    def __init__(self, slots, queue=8, *, sampler=None, clock=time.monotonic):
        if slots < 1 or not 0 <= queue <= 1024:
            raise ValueError("invalid CPU capacity")
        self.slots = slots
        self.capacity = slots + queue
        self.clock = clock
        self.sampler = sampler or HostSampler()
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.heartbeat = clock()
        self.reason = ""
        self.epoch = 0
        self.healthy_since = None
        self.high_wait = 0
        self.pending = self.peak = self.active = 0
        self.full_since = None
        self.rejections = Counter()
        self.trips = Counter()

    def snapshot(self):
        with self.lock:
            self._check_time(self.clock())
            return dict(
                reason=self.reason,
                trips=dict(self.trips),
                rejected=dict(self.rejections),
                pending=self.pending,
                active=self.active,
                peak=self.peak,
                capacity=self.capacity,
            )

    def _trip(self, reason):
        if not self.reason:
            self.epoch += 1
            self.trips[reason] += 1
            self.reason = reason
        self.healthy_since = None

    def _check_time(self, now):
        if now - self.heartbeat >= self.stale:
            self._trip("monitor_stale")
        if self.full_since is not None and now - self.full_since >= self.stall:
            self._trip("cpu_stalled")

    def tick(self):
        try:
            sample = self.sampler()
        except Exception:
            sample = None
        now = self.clock()
        with self.lock:
            self._check_time(now)
            self.heartbeat = now
            if sample is None:
                self._trip("monitor_error")
            elif sample.load >= 64:
                self._trip("load")
            elif sample.blocked >= 16:
                self._trip("blocked")
            else:
                self.high_wait = self.high_wait + 1 if sample.iowait >= 0.25 else 0
                if self.high_wait >= 2:
                    self._trip("iowait")
                if self.reason:
                    # Require sustained quiet with no stalled work left.
                    if (
                        self.active
                        or sample.load >= 48
                        or sample.blocked >= 8
                        or sample.iowait >= 0.10
                    ):
                        self.healthy_since = None
                    elif self.healthy_since is None:
                        self.healthy_since = now
                    elif now - self.healthy_since >= self.recovery:
                        self.reason = ""
                        self.healthy_since = None

    def _monitor(self):
        last = ""
        while not self.stop.wait(self.interval):
            self.tick()
            state = self.snapshot()
            if last != state["reason"]:
                last = state["reason"]
                log.warning("search pressure changed: %s", state)

    def __enter__(self):
        self.tick()
        self.check()
        self.thread = threading.Thread(
            target=self._monitor, daemon=True, name="search-pressure"
        )
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join(1)

    def _check(self, epoch=None):
        self._check_time(self.clock())
        if self.reason or (epoch is not None and epoch != self.epoch):
            raise Unavailable(self.reason or "circuit_changed")

    def check(self, epoch=None):
        with self.lock:
            self._check(epoch)

    @contextmanager
    def request(self, cpu):
        # Count followers as well as leaders before they can wait on a cache flight.
        with self.lock:
            self._check()
            if cpu:
                if self.pending >= self.capacity:
                    raise Unavailable("cpu_queue_full")
                self.pending += 1
                self.peak = max(self.pending, self.peak)
            epoch = self.epoch
        try:
            yield epoch
        finally:
            if cpu:
                with self.lock:
                    self.pending -= 1

    @contextmanager
    def running_cpu(self, epoch):
        with self.lock:
            self._check(epoch)
            self.active += 1
            if self.active == self.slots:
                self.full_since = self.clock()
        try:
            yield
        finally:
            with self.lock:
                self.active -= 1
                self.full_since = None

    def rejected(self, reason):
        with self.lock:
            self.rejections[reason] += 1
