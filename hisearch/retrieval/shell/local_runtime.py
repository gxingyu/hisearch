"""Stage a private copy once. The serving process never reads the source mount."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from pathlib import Path

from .restricted import build_runtime, check_runtime
from .sharder import build_shards

SHARDS = ".hisearch_shards_32"
FILE = "wiki_corpus.jsonl"


def device(path):
    """Only directly identifiable local block mounts can be I/O throttled."""
    path = Path(path)
    if not path.is_absolute() or path.resolve(strict=True) != path:
        raise ValueError("need a canonical local path")
    dev = path.stat().st_dev
    number = f"{os.major(dev)}:{os.minor(dev)}"
    mounts = [
        row.split() for row in Path("/proc/self/mountinfo").read_text().splitlines()
    ]
    types = {row[row.index("-") + 1] for row in mounts if row[2] == number}
    disk = (
        Path("/sys/dev/block", number).resolve(strict=True) if os.major(dev) else None
    )
    if not disk or not types or not types <= {"xfs", "ext4"}:
        raise ValueError(f"unverified local storage for {path} ({types})")
    if (disk / "partition").exists():
        disk = disk.parent
    if not disk.name.startswith(("nvme", "sd", "vd", "xvd")):
        raise ValueError("unsupported block device for throttling")
    return (disk / "dev").read_text().strip()


def validate(jail, corpus, shards):
    jail, corpus, shards = map(Path, (jail, corpus, shards))
    root = jail.parent
    if (
        jail != root / "jail"
        or corpus != root / "corpus" / FILE
        or shards != corpus.parent / SHARDS
        or root.stat().st_uid
        or root.stat().st_mode & 0o077
    ):
        raise ValueError("expected private staged search runtime")
    number = device(root)
    dev = root.stat().st_dev
    paths = [
        jail,
        corpus.parent,
        shards,
        corpus,
        shards / "manifest.json",
        *(shards / f"shard_{i:02d}" for i in range(32)),
    ]
    for i, path in enumerate(paths):
        st = path.lstat()
        if (
            st.st_dev != dev
            or st.st_uid
            or st.st_mode & 0o022
            or not (stat.S_ISDIR if i < 3 else stat.S_ISREG)(st.st_mode)
        ):
            raise ValueError(f"unsafe or non-local search path: {path}")
    manifest = json.loads((shards / "manifest.json").read_text())
    if manifest["src"] != str(corpus) or manifest["shards"] != [
        p.name for p in paths[5:]
    ]:
        raise ValueError("local shard manifest mismatch")
    return number


def stage(src, parent, rate_mib=128, *, guard=None):
    parent = Path(parent)
    device(parent)
    if not 1 <= rate_mib <= 256:
        raise ValueError("staging rate must be 1..256 MiB/s")
    src = Path(src)
    if not src.is_file() or shutil.disk_usage(parent).free < src.stat().st_size * 2 + (
        1 << 30
    ):
        raise ValueError("missing corpus or insufficient local disk space")
    root = Path(tempfile.mkdtemp(prefix="hisearch.", dir=parent))
    try:
        dst = root / "corpus" / FILE
        dst.parent.mkdir(mode=0o700)
        digest = hashlib.sha256()
        start = time.monotonic()
        size = 0
        with src.open("rb") as reader, dst.open("xb") as writer:
            while chunk := reader.read(1 << 20):
                if guard:
                    guard.check()
                writer.write(chunk)
                digest.update(chunk)
                size += len(chunk)
                time.sleep(max(0, start + size / (rate_mib << 20) - time.monotonic()))
        dst.chmod(0o400)
        shards = dst.parent / SHARDS
        if guard:
            guard.check()
        manifest = build_shards(str(dst), str(shards), 32)
        verify = hashlib.sha256()
        for name in manifest["shards"]:
            path = shards / name
            with path.open("rb") as f:
                while chunk := f.read(1 << 20):
                    if guard:
                        guard.check()
                    verify.update(chunk)
            path.chmod(0o400)
        if (
            not size
            or digest.hexdigest() != manifest["src_sha256"]
            or digest.digest() != verify.digest()
        ):
            raise ValueError("inconsistent staged corpus")
        jail = root / "jail"
        build_runtime(jail, rg_path=shutil.which("rg"))
        validate(jail, dst, shards)
        check_runtime(jail)
        return root
    except BaseException:
        shutil.rmtree(root)
        raise


if __name__ == "__main__":
    import contextlib
    import sys

    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("--parent", required=True, help="Local directory for the staged runtime")
    args = p.parse_args()
    from .limits import isolated
    from .pressure import PressureGuard

    with (
        contextlib.redirect_stdout(sys.stderr),
        isolated(device(args.parent)),
        PressureGuard(1) as guard,
    ):
        result = stage(args.source, args.parent, guard=guard)
    print(result)
