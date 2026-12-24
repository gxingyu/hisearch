"""Optional CUDA backend for the restricted daemon. No command execution here."""

from __future__ import annotations

import ctypes as ct
from concurrent.futures import Future
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time

from .literal_index import LiteralIndex
from .restricted import RG_OPTIONS
from .subprocesses import bound_output

_I, _WORD, _BEGIN, _END, _MORE = 1, 2, 4, 8, 16
_BATCH, _HITS = 8, 128


class _Part(ct.Structure):
    _fields_ = [(s, ct.c_int) for s in ("start", "length", "stage", "flags")]


class _Query(ct.Structure):
    _fields_ = [
        ("limit", ct.c_int),
        ("parts", ct.c_int),
        ("grams", ct.c_int),
        ("part", _Part * 16),
        ("gram", ct.c_int * 32),
        ("text", ct.c_ubyte * 1024),
    ]


class _Source(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("size", ct.c_size_t), ("index", ct.c_void_p)]


class _Range(ct.Structure):
    _fields_ = [("ptr", ct.c_void_p), ("size", ct.c_size_t), ("number", ct.c_size_t)]


def _pattern(pattern, flags, prog):
    """Return alternatives split into ordered nonempty pieces, or decline."""
    if "F" in flags:
        alternatives = [pattern]
    elif prog == "grep":
        # GNU grep basic syntax uses escaped alternation. Leave every other
        # escape and all ambiguous ERE/BRE punctuation to the actual program.
        alternatives = pattern.split(r"\|")
    else:
        # rg treats an escaped pipe as a literal pipe, unlike basic grep.
        alternatives = re.split(r"(?<!\\)\|", pattern)
    for alt in alternatives:
        bits = _I if "i" in flags else 0
        if "w" in flags:
            if not alt or not alt[0].isalnum() or not alt[-1].isalnum():
                raise ValueError
            bits |= _WORD
        begin = end = False
        if "F" in flags:
            pieces = [alt]
        else:
            if prog == "rg" and r"\|" in alt:
                if "\x01" in alt:
                    raise ValueError
                alt = alt.replace(r"\|", "\x01")
            elif "\x01" in alt:
                raise ValueError
            if re.search(
                r"[\\*+?{}()\[\]|^$]",
                alt.removeprefix("^").removesuffix("$").replace(".*", ""),
            ):
                raise ValueError
            begin, end = alt.startswith("^"), alt.endswith("$")
            pieces = alt.removeprefix("^").removesuffix("$").split(".*")
            if len(pieces) > 1 and bits & _WORD:
                raise ValueError
            pieces = [s.replace(".", "\0").replace("\x01", "|") for s in pieces]
        for i, piece in enumerate(pieces):
            if not piece:
                raise ValueError
            if bits & _I:
                # Input is verified ASCII. Avoid Unicode case equivalences
                # such as long s or Kelvin sign in case-insensitive rg.
                if prog == "rg" and any(
                    not c.isascii()
                    and (
                        c.upper().isascii()
                        or c.casefold().isascii()
                        or c.lower().isascii()
                    )
                    for c in piece
                ):
                    raise ValueError
                piece = piece.translate(_LOWER)
            f = bits | (_BEGIN if begin and i == 0 else 0)
            if i + 1 < len(pieces):
                f |= _MORE
            elif end:
                f |= _END
            yield piece.encode(), f, len(alternatives) == 1


_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def compile_query(commands: list[list[str]]) -> _Query | None:
    """Consume only argv produced by restricted.compile_pipeline, never raw shell."""
    q = _Query()
    q.numbered = False
    tail = commands[-1]
    if tail[0] == "head":
        match = re.fullmatch(r"head (?:-n ?|-)([0-9]+)", " ".join(tail))
        if not match or not 1 <= int(match[1]) <= _HITS:
            return None
        q.limit = int(match[1])
    elif tail[0] in ("rg", "grep"):
        q.limit = _HITS
    elif tail != ["wc", "-l"]:
        return None
    body = commands if tail[0] in ("rg", "grep") else commands[:-1]
    if body and body[0] == ["cat"]:
        body = body[1:]
    if not body:
        return None
    pos = 0
    grams = set()
    for stage, cmd in enumerate(body):
        if cmd[0] not in ("rg", "grep") or cmd[-2:] != ["--", "-"] or cmd[-4] != "-e":
            return None
        args = cmd[1:-4]
        if cmd[0] == "rg":
            if args[: len(RG_OPTIONS)] != RG_OPTIONS:
                return None
            args = args[len(RG_OPTIONS) :]
        if not all(re.fullmatch("-[iFwn]+", arg) for arg in args):
            return None
        flags = "".join(args)
        if "n" in flags:
            if len(body) != 1:
                return None
            q.numbered = True
        if flags.count("F") > 1:
            return None
        try:
            for data, bits, required in _pattern(cmd[-3], flags, cmd[0]):
                if pos + len(data) > len(q.text) or q.parts == len(q.part):
                    return None
                q.part[q.parts] = _Part(pos, len(data), stage, bits)
                q.parts += 1
                q.text[pos : pos + len(data)] = data
                pos += len(data)
                if required:
                    for i in range(len(data) - 3):
                        gram = data[i : i + 4]
                        if 0 not in gram:
                            # Same 32-bit rolling hash as literal_index.c.
                            key = int.from_bytes(gram, "big") | 0x20202020
                            grams.add(((key * 0x7F4A7C15) & 0xFFFFFFFF) >> 20)
        except ValueError:
            return None
    rows = sorted(grams)[:32]
    q.grams = len(rows)
    q.gram[: len(rows)] = rows
    return q


def _load_library():
    source = Path(__file__).with_suffix(".cu")
    with tempfile.TemporaryDirectory(prefix="hisearch_cuda_") as directory:
        path = Path(directory) / "gpu.so"
        subprocess.run(
            [
                "nvcc",
                "-std=c++17",
                "-arch=native",
                "-O3",
                "--shared",
                "-Xcompiler=-fPIC",
                str(source),
                "-o",
                str(path),
            ],
            check=True,
            timeout=120,
        )
        lib = ct.CDLL(str(path))
    ptr, integer = ct.c_void_p, ct.c_int
    lib.gpu_create.argtypes = [
        integer,
        ct.POINTER(_Source),
        integer,
        ct.POINTER(ptr),
        ct.POINTER(ct.c_size_t),
    ]
    lib.gpu_create.restype = ct.c_char_p
    lib.gpu_free.argtypes = [ptr]
    lib.gpu_free.restype = None
    lib.gpu_search.argtypes = [
        ct.POINTER(ptr),
        integer,
        ct.POINTER(_Query),
        integer,
        ct.POINTER(_Range),
        ct.POINTER(ct.c_uint64),
    ]
    lib.gpu_search.restype = ct.c_char_p
    return lib


class GpuIndex:
    """One ordered group of immutable shards per GPU. One shared batch in flight."""

    def __init__(self, index: LiteralIndex, devices: list[int]):
        self._index = index  # owns all mapped source ranges
        shards = index._shards
        if (
            not devices
            or len(set(devices)) != len(devices)
            or len(devices) > len(shards)
            or min(devices) < 0
        ):
            raise ValueError(
                "expected distinct CUDA ordinals, at most one per nonempty shard"
            )
        self._lib = _load_library()
        self._devices = (ct.c_void_p * len(devices))()
        self.device_bytes = []
        self._lock = threading.Lock()
        self._pending = []
        self._running = False
        self._error = None
        try:
            for i, ordinal in enumerate(devices):
                group = shards[
                    i * len(shards) // len(devices) : (i + 1)
                    * len(shards)
                    // len(devices)
                ]
                sources = (_Source * len(group))(
                    *(
                        _Source(addr, len(data), ct.addressof(table))
                        for data, addr, table in group
                    )
                )
                handle, size = ct.c_void_p(), ct.c_size_t()
                error = self._lib.gpu_create(
                    ordinal, sources, len(group), ct.byref(handle), ct.byref(size)
                )
                if error:
                    raise RuntimeError(error.decode())
                self._devices[i] = handle
                self.device_bytes.append(size.value)
        except BaseException:
            self.close()
            raise

    def close(self):
        with self._lock:
            if self._running:
                raise RuntimeError("GPU searches still active")
            self._error = "GPU index closed"
            for i, handle in enumerate(self._devices):
                if handle:
                    self._lib.gpu_free(handle)
                    self._devices[i] = None

    def _batch(self, queries):
        n = len(queries)
        ranges = (_Range * (n * _HITS))()
        counts = (ct.c_uint64 * n)()
        error = self._lib.gpu_search(
            self._devices, len(self._devices), (_Query * n)(*queries), n, ranges, counts
        )
        if error:
            raise RuntimeError(error.decode())
        results = []
        for i, (q, count) in enumerate(zip(queries, counts)):
            if not q.limit:
                results.append(f"{count}\n")
            else:
                lines = ranges[i * _HITS : i * _HITS + count]
                output = bytearray()
                for line in lines:
                    if q.numbered:
                        output.extend(f"{line.number}:".encode())
                    output.extend(ct.string_at(line.ptr, line.size))
                results.append(bound_output(output.decode("ascii")))
        return results

    def search(self, query: _Query, deadline: float):
        # Concurrent callers coalesce while a previous batch runs. No timer or
        # per-request worker. Hand the next batch to one waiting caller.
        ticket = threading.Event()
        future = Future()
        with self._lock:
            if self._error:
                raise RuntimeError(self._error)
            self._pending.append((ticket, future, query, deadline))
            if not self._running:
                self._running = True
                ticket.set()
        ticket.wait()
        if not future.done():
            with self._lock:
                batch = self._pending[:_BATCH]
                del self._pending[:_BATCH]
            try:
                active = []
                for entry in batch:
                    if entry[3] <= time.monotonic():
                        entry[1].set_result(("", -1))
                    else:
                        active.append(entry)
                if active:
                    results = self._batch([entry[2] for entry in active])
                    for (_, f, _, limit), output in zip(active, results):
                        f.set_result(
                            (output, 0) if time.monotonic() < limit else ("", -1)
                        )
            except Exception as exc:
                with self._lock:
                    self._error = str(exc)
                    batch += self._pending
                    self._pending = []
                for _, f, _, _ in batch:
                    if not f.done():
                        f.set_exception(exc)
            finally:
                with self._lock:
                    for event, *_ in batch:
                        event.set()
                    self._running = bool(self._pending)
                    if self._pending:
                        self._pending[0][0].set()
        return future.result()
