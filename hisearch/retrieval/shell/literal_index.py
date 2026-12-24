"""Optional, read-only accelerator for RL's fixed-string ripgrep pipelines.

The table is local to the daemon. The corpus is file-backed, just as it is for
rg --mmap. Shards must remain immutable for the daemon lifetime.
"""

from __future__ import annotations

import ctypes as ct
import logging
import mmap
import os
import re
import shlex
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .pipeline import Plan, Stage, Strategy, classify, parse_pipeline
from .runners import BoundedPrefixResult
from .subprocesses import bound_output

logger = logging.getLogger(__name__)

# Match a small shell grammar, not just shlex tokens (expansion, globs and
# quoted escapes may be interpreted differently by bash). Only accelerate the
# explicit --no-config form for rg, and simple GNU grep filters.
_STAGE = re.compile(
    r"""(?:rg[ \t]+--mmap[ \t]+--no-config|grep)[ \t]+"""
    r"""(?P<flags>(?:-[iFw]{1,3}[ \t]+)*)"""
    r"""(?:"(?P<double>(?:[^"$`\\]|\\[^$`])+)"|'(?P<single>[^']+)'|(?P<bare>[a-zA-Z0-9_./-]+))"""
    r"""(?P<after>(?:[ \t]+-[iFw]{1,3})*)"""
    r"""(?:[ \t]+(?P<file>wiki_corpus\.jsonl|corpus\.jsonl))?"""
)

# A second -F toggles fixed-string mode again. It does not introduce a
# second pattern like -e. A missing extra filename contributes no lines, but
# makes rg print the corpus filename before each match. Only recognize exact
# literal commands without expansion, other stages, paths or special files.
_EXTRA_FILE = re.compile(
    r'rg --mmap --no-config (?P<args>(?:(?:"[^"$`\\\r\n]+"|[a-zA-Z0-9_,.-]+)[ \t]+){2,20})'
    r'wiki_corpus\.jsonl[ \t]*\|[ \t]*head -n (?P<n>[1-9][0-9]{0,2})'
)
_SIMPLE_REGEX = re.compile(r"[A-Za-z0-9 ,:/&'_!-]+")


def _word_compatible(text: str) -> bool:
    # Limit -w to patterns that begin and end inside a word.
    return bool(text and text[0].isalnum() and text[-1].isalnum())


def missing_file_key(command: str, corpus: str) -> str | None:
    """Identify equivalent read-only indexed searches. Never run this key in a shell."""
    if os.path.basename(corpus) != "wiki_corpus.jsonl":
        return None
    match = _EXTRA_FILE.fullmatch(command)
    if not match or int(match["n"]) > 128:
        return None
    flags = ""
    positional = []
    for arg in shlex.split(match["args"]):
        if arg.startswith("-"):
            if not re.fullmatch(r"-[iFw]{1,3}", arg):
                return None
            flags += arg[1:]
        else:
            positional.append(arg)
    if len(positional) < 2:
        return None
    term, *names = positional
    if not term.isascii() or not term.isprintable() or "corpus.jsonl" in term:
        return None
    if "F" not in flags and not _SIMPLE_REGEX.fullmatch(term):
        return None
    if "w" in flags and not _word_compatible(term):
        return None
    for name in names:
        if not re.fullmatch(r"[\w][\w .,&'()-]{0,126}", name):
            return None
        try:
            os.lstat(os.path.join(os.path.dirname(corpus), name))
        except FileNotFoundError:
            continue
        except OSError:
            return None
        return None
    canonical = "-F" + ("i" if "i" in flags else "") + ("w" if "w" in flags else "")
    return f'rg --mmap --no-config {canonical} "{term}" wiki_corpus.jsonl | head -n {match["n"]}'


class _Term(ct.Structure):
    _fields_ = [("text", ct.c_char_p), ("length", ct.c_size_t), ("insensitive", ct.c_int), ("word", ct.c_int)]


def _terms(stages: tuple[Stage, ...], corpus_token: str) -> list[_Term] | None:
    terms = []
    for i, stage in enumerate(stages):
        match = _STAGE.fullmatch(stage.raw)
        if not match or match["file"] != (corpus_token if i == 0 else None):
            return None
        if stage.prog == "grep" and match["after"]:
            return None  # GNU grep may stop parsing flags after a pattern.
        text = stage.tokens[-1 - int(i == 0) - len(match["after"].split())]
        flags = match["flags"] + match["after"]
        if "w" in flags and not _word_compatible(text):
            return None
        if "F" not in flags and not _SIMPLE_REGEX.fullmatch(text):
            return None
        if (
            not text
            or text.startswith("-")
            or corpus_token in text
            or not text.isascii()
            or not text.isprintable()
        ):
            return None
        insensitive = "i" in flags
        literal = (text.lower() if insensitive else text).encode("ascii")
        terms.append(_Term(literal, len(literal), insensitive, "w" in flags))
    return sorted(terms, key=lambda term: term.length, reverse=True)


def _load_library():
    source = Path(__file__).with_suffix(".c")
    with tempfile.TemporaryDirectory(prefix="hisearch_index_") as directory:
        library = os.path.join(directory, "literal.so")
        subprocess.run(
            ["cc", "-O3", "-std=c11", "-fPIC", "-shared", str(source), "-o", library], check=True, timeout=30
        )
        lib = ct.CDLL(library)
    size, ptr = ct.c_size_t, ct.c_void_p
    lib.index_bytes.argtypes = [size]
    lib.index_bytes.restype = size
    lib.build_index.argtypes = [ptr, size, ptr]
    lib.build_index.restype = ct.c_int
    lib.search_index.argtypes = [
        ptr,
        size,
        ptr,
        ct.POINTER(_Term),
        size,
        size,
        ct.POINTER(ct.c_uint64),
        ct.c_double,
    ]
    lib.search_index.restype = ct.c_int
    return lib


class LiteralIndex:
    def __init__(self, paths: list[str], budget: int, workers: int):
        started = time.monotonic()
        self._lib = _load_library()
        sizes = [os.path.getsize(path) for path in paths]
        self.index_bytes = sum(self._lib.index_bytes(size) for size in sizes if size)
        if self.index_bytes > budget:
            raise ValueError(f"index needs {self.index_bytes} bytes, budget is {budget}")

        def build(item):
            path, size = item
            with open(path, "rb") as stream:
                if os.fstat(stream.fileno()).st_size != size:
                    raise ValueError("shard changed during index build")
                # ACCESS_COPY allows ctypes.from_buffer without copying or
                # modifying the file. Native search only reads these pages.
                data = mmap.mmap(stream.fileno(), size, access=mmap.ACCESS_COPY)
            address = ct.addressof(ct.c_char.from_buffer(data))
            table = ct.create_string_buffer(self._lib.index_bytes(size))
            if not self._lib.build_index(address, size, table):
                raise ValueError("literal search requires LF-terminated ASCII shards with bounded lines")
            return data, address, table

        with ThreadPoolExecutor(max_workers=workers) as pool:
            self._shards = list(pool.map(build, ((p, n) for p, n in zip(paths, sizes) if n)))
        logger.info("literal index ready: %d bytes, %.2fs", self.index_bytes, time.monotonic() - started)

    def first_stage(self, stage: Stage, corpus_token: str, deadline: float,
                    max_bytes: int, shard_count: int) -> BoundedPrefixResult | None:
        """Read a complete literal prefix for a pipeline with nonliteral filters."""
        terms = _terms((stage,), corpus_token)
        if not terms:
            return None
        started = time.monotonic()
        # Match run_first_stage_bounded's cap and never cache a partial prefix.
        cap = max(1, max_bytes // shard_count)
        limit = min(1024, cap + 1)
        ranges = (ct.c_uint64 * (2 * limit))()
        needles = (_Term * 1)(*terms)
        output = bytearray()
        for data, address, table in self._shards:
            count = self._lib.search_index(address, len(data), table, needles, 1, limit, ranges, deadline)
            if count < 0 or time.monotonic() >= deadline:
                return BoundedPrefixResult(b"", -1, False, time.monotonic() - started)
            offset = len(output)
            for i in range(count):
                start, end = ranges[2 * i], ranges[2 * i + 1]
                if len(output) - offset + end - start > cap:
                    return BoundedPrefixResult(b"", 0, True, time.monotonic() - started)
                output.extend(data[start:end])
            if count == limit:
                return None  # More matches possible. Use the bounded subprocess path.
        return BoundedPrefixResult(bytes(output), 0 if output else 1, False, time.monotonic() - started)

    def search(
        self, plan: Plan, corpus_token: str, timeout: float, *, with_filename: bool = False
    ) -> tuple[str, int] | None:
        # A single cat with no flags feeds exactly the original file bytes.
        # Reclassify only for the strict grammar above. Never run a rewritten
        # shell command if any of the stages cannot use the index.
        if (
            plan.strategy == Strategy.FALLBACK
            and len(plan.stages) >= 3
            and plan.stages[0].raw == f"cat {corpus_token}"
        ):
            rest = [stage.raw for stage in plan.stages[1:]]
            rest[0] += " " + corpus_token
            plan = classify(parse_pipeline(" | ".join(rest)))
        if plan.strategy not in (Strategy.HEAD, Strategy.COUNT) or not plan.stages[-1].raw.isascii():
            return None
        if plan.strategy == Strategy.HEAD and not 1 <= plan.head_n <= 128:
            return None
        terms = _terms(plan.stages[:-1], corpus_token)
        if not terms:
            return None
        deadline = time.monotonic() + timeout
        needles = (_Term * len(terms))(*terms)
        if plan.strategy == Strategy.COUNT:
            total = 0
            for data, address, table in self._shards:
                if len(data) > 0x7fffffff:  # search_index returns a signed int
                    return None
                count = self._lib.search_index(
                    address, len(data), table, needles, len(terms), len(data), None, deadline
                )
                if count < 0 or time.monotonic() >= deadline:
                    return "", -1
                total += count
            return f"{total}\n", 0
        ranges = (ct.c_uint64 * (2 * plan.head_n))()
        lines = []
        for data, address, table in self._shards:
            count = self._lib.search_index(
                address, len(data), table, needles, len(terms), plan.head_n - len(lines), ranges, deadline
            )
            if count < 0 or time.monotonic() >= deadline:
                return "", -1
            lines.extend(data[ranges[2 * i] : ranges[2 * i + 1]] for i in range(count))
            if len(lines) == plan.head_n:
                break
        # Without pipefail the exit code is head's, including on an empty result.
        if with_filename:
            prefix = corpus_token.encode("ascii") + b":"
            lines = [prefix + line for line in lines]
        return bound_output(b"".join(lines).decode("ascii")), 0
