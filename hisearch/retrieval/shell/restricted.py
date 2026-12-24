"""Closed corpus-only grammar and filesystem isolation for generated searches.

The parent alone opens one approved regular file. Every program runs as an
unprivileged user inside a runtime containing only tools and shared libraries.
No stage is given a filename or a shell. A cached prefix is also stdin-only.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

from .pipeline import parse_pipeline

JAIL = "HISEARCH_SEARCH_JAIL"
FILES = ("corpus.jsonl", "wiki_corpus.jsonl")
TOOLS = ("rg", "grep", "cat", "head", "tail", "wc", "cut")
ENV = {"LC_ALL": "C", "PATH": "/bin", "RAYON_NUM_THREADS": "1"}

RG_OPTIONS = [
    "--mmap",
    "--no-config",
    "--threads",
    "1",
    "--regex-size-limit",
    "8M",
    "--dfa-size-limit",
    "16M",
]


def search_args(name, args):
    flags, patterns, positional = [], [], []
    literal = False
    it = iter(args)
    for arg in it:
        if literal or not arg.startswith("-") or arg == "-":
            positional.append(arg)
        elif arg == "--":
            literal = True
        elif arg in ("-e", "--regexp"):
            patterns.append(next(it, None))
        elif arg in ("--mmap", "--no-config") and name == "rg":
            continue
        elif arg in (
            "--fixed-strings",
            "--ignore-case",
            "--word-regexp",
            "--only-matching",
            "--line-number",
            "--invert-match",
            "--count",
        ):
            flags.append(arg)
        elif re.fullmatch(r"-[iFwvnocax]+", arg) or (
            name == "grep" and re.fullmatch(r"-[iFEwvnocax]+", arg)
        ):
            flags.append(arg)
        elif arg in (
            "-A",
            "-B",
            "-C",
            "-m",
            "--context",
            "--before-context",
            "--after-context",
            "--max-count",
        ):
            n = next(it, "")
            if not re.fullmatch(r"[0-9]{1,4}", n):
                raise ValueError("expected bounded numeric option")
            flags.extend([arg, n])
        elif re.fullmatch(r"-[ABCm][0-9]{1,4}", arg):
            flags.append(arg)
        else:
            raise ValueError("unsupported search option")
    if not patterns:
        patterns = positional[:1]
        positional = positional[1:]
    if not patterns or any(not p for p in patterns) or positional not in ([], ["-"]):
        raise ValueError("expected a search pattern and no additional file operands")
    forced = RG_OPTIONS if name == "rg" else []
    return [name, *forced, *flags, *(t for p in patterns for t in ("-e", p)), "--", "-"]


def compile_pipeline(command, *, downstream=False, shards=()):
    if (
        not isinstance(command, str)
        or len(command) > 4096
        or any(c in command for c in "\0\r\n")
    ):
        raise ValueError("invalid search command")
    stages = parse_pipeline(command)
    if len(stages) > 6:
        raise ValueError("too many search stages")
    source = None
    commands = []
    for i, stage in enumerate(stages):
        name, *args = stage.tokens
        if name not in TOOLS:
            raise ValueError("only corpus search and stream filters are supported")
        if not i and not downstream:
            if not args or (args[-1] not in FILES and args[-1] not in shards):
                raise ValueError("first stage must end with corpus.jsonl")
            source = args.pop()
        if name in ("rg", "grep"):
            commands.append(search_args(name, args))
            continue
        if args and args[-1] == "-":
            args.pop()
        if name in ("head", "tail"):
            if args and not (
                len(args) == 1
                and re.fullmatch(r"-(?:n)?[0-9]{1,4}", args[0])
                or len(args) == 2
                and args[0] == "-n"
                and re.fullmatch(r"[0-9]{1,4}", args[1])
            ):
                raise ValueError("expected a bounded line count")
        elif name == "wc":
            if len(args) > 1 or args and not re.fullmatch(r"-[lwc]+", args[0]):
                raise ValueError("unsupported wc options")
        elif name == "cut":
            if not re.fullmatch(r"(?:-d ?\S )?-[fbc] ?[0-9,-]{1,32}", " ".join(args)):
                raise ValueError("unsupported cut options")
            # Construct options from matched fields, never pass through extra operands.
            match = re.fullmatch(
                r"(?:-d ?(\S) )?(-[fbc]) ?([0-9,-]{1,32})", " ".join(args)
            )
            delim, kind, fields = match.groups()
            args = (["-d", delim] if delim else []) + [kind, fields]
        elif args:
            raise ValueError("unexpected file or option")
        commands.append([name, *args])
    return source, commands


def build_runtime(root, *, rg_path="/usr/local/bin/rg"):
    """Create a fresh minimal runtime under a private local parent."""
    root = Path(root)
    root.mkdir(mode=0o700)
    for name in TOOLS:
        src = Path(rg_path if name == "rg" else "/usr/bin/" + name)
        dest = root / "bin" / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)
        dest.chmod(0o555)
        deps = subprocess.run(
            ["/usr/bin/ldd", str(src)],
            env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
            capture_output=True,
            text=True,
        )
        info = deps.stdout + deps.stderr
        if (
            deps.returncode
            and "statically linked" not in info
            and "not a dynamic executable" not in info
        ):
            raise RuntimeError("could not resolve runtime dependencies")
        for dep in re.findall(r"\s(/[^\s]+)\s+\(0x", info):
            target = root / dep.lstrip("/")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(dep, target)
                target.chmod(0o555)
    for folder in root.rglob("*"):
        if folder.is_dir():
            folder.chmod(0o555)
    root.chmod(0o555)


def sandbox_command(root, argv):
    return [
        "/usr/bin/prlimit",
        "--as=536870912",
        "--cpu=25",
        "--nofile=64",
        "--fsize=0",
        "--core=0",
        "--",
        "/usr/sbin/chroot",
        "--userspec=65534:65534",
        "--groups=65534",
        str(root),
        "/bin/" + argv[0],
        *argv[1:],
    ]


def check_runtime(root):
    root = Path(root)
    if (
        not root.is_absolute()
        or root.resolve() != root
        or root.parent.stat().st_mode & 0o077
    ):
        raise RuntimeError("private absolute search runtime required")
    if (
        root.parent.stat().st_uid != 0
        or root.stat().st_uid != 0
        or root.stat().st_mode & 0o222
    ):
        raise RuntimeError("untrusted search runtime")
    for name in TOOLS:
        result = subprocess.run(
            sandbox_command(root, [name, "--version"]),
            env=ENV,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=5,
        )
        if result.returncode:
            raise RuntimeError(f"isolated {name} failed startup check")


def open_source(source, root):
    corpus = root.parent / "corpus"
    path = corpus / "wiki_corpus.jsonl" if source in FILES else Path(source)
    if (
        path.parent not in (corpus, corpus / ".hisearch_shards_32")
        or path.parent.resolve() != path.parent
    ):
        raise ValueError("non-local input")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    stream = os.fdopen(fd, "rb")
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_dev != root.stat().st_dev:
        stream.close()
        raise ValueError("search input must be regular")
    return stream


def launch(command, downstream, children):
    root = Path(os.environ[JAIL])
    shards = {
        str(root.parent / "corpus" / ".hisearch_shards_32" / f"shard_{i:02d}")
        for i in range(32)
    }
    source, commands = compile_pipeline(command, downstream=downstream, shards=shards)
    previous = None if downstream else open_source(source, root)
    for i, argv in enumerate(commands):
        try:
            child = subprocess.Popen(
                sandbox_command(root, argv),
                env=ENV,
                stdin=previous if previous is not None else subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
                if i == len(commands) - 1
                else subprocess.DEVNULL,
                start_new_session=True,
                close_fds=True,
            )
            children.append(child)
        finally:
            if previous is not None:
                previous.close()
        previous = child.stdout
