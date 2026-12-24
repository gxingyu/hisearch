from __future__ import annotations

import os
import selectors
import signal
import subprocess
import time
import threading
from contextlib import contextmanager
from dataclasses import dataclass

from .restricted import JAIL, launch
from .pressure import PressureGuard
from hisearch.retrieval.shell_syntax import split_pipeline


OUTPUT_TRUNCATION_MARKER = "\n[... output truncated at source byte limit]"


@dataclass
class PipelineResult:
    stdout: str | bytes
    stderr: str | bytes
    returncode: int
    truncated: bool = False


def bound_output(contents: str) -> str:
    limit = int(os.environ.get("HISEARCH_TOOL_MAX_OUTPUT_BYTES", "0"))
    if limit <= 0 or len(contents) <= limit // 4:
        return contents
    encoded = contents.encode("utf-8")
    if len(encoded) <= limit:
        return contents
    return encoded[:limit].decode("utf-8", errors="ignore") + OUTPUT_TRUNCATION_MARKER


# Installed only in the dedicated protected daemon, before workers start.
pipeline_guard: PressureGuard | None = None


def _check_pressure():
    if pipeline_guard is not None:
        pipeline_guard.check()


_slots = threading.Condition()
_free = 16


@contextmanager
def _reserve(command, deadline):
    # Reserve a complete pipeline atomically. Partial reservations can deadlock.
    global _free
    needed = len(split_pipeline(command))
    if needed > 6:
        raise ValueError("too many stages")
    with _slots:
        while _free < needed:
            _check_pressure()
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(command, 0)
            _slots.wait(min(.05, left))
        _check_pressure()
        _free -= needed
    try:
        yield
    finally:
        with _slots:
            _free += needed
            _slots.notify_all()


def run_pipeline(command, *, timeout, **kwargs):
    if JAIL not in os.environ:
        return _run_pipeline(command, timeout=timeout, **kwargs)
    if not isinstance(command, str):
        raise ValueError("restricted search requires a pipeline")
    deadline = time.monotonic() + min(timeout, 30)
    with _reserve(command, deadline):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(command, timeout)
        return _run_pipeline(command, timeout=remaining, **kwargs)


def _run_pipeline(
    command: str | list[str],
    *,
    timeout: float,
    env: dict | None = None,
    cwd: str | None = None,
    input: str | bytes | None = None,
    text: bool = True,
    max_output_bytes: int | None = None,
) -> PipelineResult:
    if max_output_bytes is None:
        max_output_bytes = int(os.environ.get("HISEARCH_TOOL_MAX_OUTPUT_BYTES", "0"))
    if max_output_bytes < 0:
        raise ValueError("max_output_bytes must be nonnegative")
    if JAIL in os.environ and not max_output_bytes:
        max_output_bytes = 65536
    input_bytes = input.encode("utf-8") if isinstance(input, str) else input
    deadline = time.monotonic() + timeout
    children = []
    if JAIL in os.environ:
        if not isinstance(command, str):
            raise ValueError("restricted search requires a parsed pipeline")
        try:
            launch(command, input_bytes is not None, children)
        except BaseException:
            for child in children:
                child.kill()
                child.wait()
                for stream in (child.stdin, child.stdout, child.stderr):
                    if stream is not None:
                        stream.close()
            raise
        process = children[-1]
    else:
        process = subprocess.Popen(
            command,
            shell=isinstance(command, str),
            executable="/bin/bash" if isinstance(command, str) else None,
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        children.append(process)
    writer = children[0].stdin
    outputs = {"stdout": bytearray(), "stderr": bytearray()}
    input_offset = 0
    truncated = False

    def kill_group():
        for child in children:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    try:
        with selectors.DefaultSelector() as selector:
            for name in outputs:
                stream = getattr(process, name)
                os.set_blocking(stream.fileno(), False)
                selector.register(stream, selectors.EVENT_READ, name)
            if input_bytes:
                os.set_blocking(writer.fileno(), False)
                selector.register(writer, selectors.EVENT_WRITE, "stdin")
            elif writer is not None:
                writer.close()
            while selector.get_map():
                _check_pressure()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, timeout)
                for key, _ in selector.select(min(remaining, 0.1)):
                    if key.data == "stdin":
                        try:
                            input_offset += os.write(key.fd, input_bytes[input_offset:input_offset + 65536])
                        except BrokenPipeError:
                            input_offset = len(input_bytes)
                        if input_offset == len(input_bytes):
                            selector.unregister(key.fileobj)
                            key.fileobj.close()
                        continue
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        key.fileobj.close()
                        continue
                    output = outputs[key.data]
                    if max_output_bytes:
                        available = max(0, max_output_bytes - len(output))
                        output.extend(chunk[:available])
                        if key.data == "stdout" and len(chunk) > available:
                            truncated = True
                            kill_group()
                    else:
                        output.extend(chunk)
            while True:
                _check_pressure()
                try:
                    returncode = process.wait(timeout=max(.001, min(.1, deadline - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        raise
    finally:
        kill_group()
        for child in children:
            child.wait()
            for stream in (child.stdin, child.stdout, child.stderr):
                if stream is not None:
                    stream.close()
    stdout, stderr = bytes(outputs["stdout"]), bytes(outputs["stderr"])
    if text:
        stdout = stdout.decode("utf-8", errors="replace")
        stderr = stderr.decode("utf-8", errors="replace")
    return PipelineResult(stdout, stderr, 0 if truncated else returncode, truncated)
