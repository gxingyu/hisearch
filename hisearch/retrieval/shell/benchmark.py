from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import resource
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .cache import SingleFlightLRU
from .daemon import SearchCoordinator
from .engine import ShardedSearchEngine
from .pipeline import Plan, Strategy
from .restricted import JAIL


def _cpu_seconds():
    return sum(r.ru_utime + r.ru_stime for r in (
        resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    ))


def replay(engine, commands, concurrency, cache_mb, clients, profile_capacities=(), entry_mb=16, result_cache_mb=512):
    coordinator = SearchCoordinator(
        engine,
        threading.BoundedSemaphore(concurrency),
        result_cache_bytes=result_cache_mb << 20,
        first_stage_cache_bytes=cache_mb << 20,
        first_stage_max_entry_bytes=entry_mb << 20,
    )
    prefix_weights = {}
    result_weights = {}
    scan_first_stage = coordinator._scan_first_stage
    completion_lock = threading.Lock()
    completed_queries = 0

    def profiled_scan(plan, corpus_token, env, deadline):
        result, cacheable = scan_first_stage(plan, corpus_token, env, deadline)
        key = coordinator._normalize_first_stage(plan.stages[0].raw, corpus_token)
        prefix_weights[key] = sys.getsizeof(result.stdout) + 512 + sys.getsizeof(key)
        return result, cacheable

    coordinator._scan_first_stage = profiled_scan

    def query(command):
        nonlocal completed_queries
        started = time.monotonic()
        value, stats = coordinator.execute(command, None, None)
        result_weights[command] = sys.getsizeof(value.stdout) + 512 + sys.getsizeof(command)
        digest = hashlib.sha256(value.stdout.encode()).hexdigest()
        with completion_lock:
            completed_queries += 1
            if completed_queries % 500 == 0:
                print(f"Completed {completed_queries}/{len(commands)} queries", flush=True)
        return time.monotonic() - started, digest, value.returncode, stats.literal_index, stats.queue_s, stats.gpu_index, stats.strategy

    cpu_started = _cpu_seconds()
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=clients) as executor:
        results = list(executor.map(query, commands))
    wall = time.monotonic() - started
    durations = sorted(result[0] for result in results)
    summary = {
        "queries": len(commands),
        "clients": clients,
        "concurrency": concurrency,
        "first_stage_cache_mb": cache_mb,
        "wall_seconds": wall,
        "cpu_seconds": _cpu_seconds() - cpu_started,
        "shard_workers": engine.shard_workers,
        "index_bytes": engine.literal_index.index_bytes if engine.literal_index else 0,
        "gpu_queries": sum(result[5] for result in results),
        "gpu_prefix_queries": sum(result[5] and result[6] == "gpu_prefix" for result in results),
        "gpu_bytes": engine.gpu_index.device_bytes if engine.gpu_index else [],
        "indexed_queries": sum(result[3] for result in results),
        "mean_queue_seconds": statistics.mean(result[4] for result in results),
        "queries_per_second": len(commands) / wall,
        "mean_seconds": statistics.mean(durations),
        "p50_seconds": statistics.median(durations),
        "p95_seconds": durations[int((len(durations) - 1) * 0.95)],
        "p99_seconds": durations[int((len(durations) - 1) * 0.99)],
        "result_cache": coordinator.result_cache.info(),
        "first_stage_cache": coordinator.first_stage_cache.info(),
        "failed_queries": sum(result[2] not in (0, 1) for result in results),
    }
    if profile_capacities:
        profiles = []
        for capacity in profile_capacities:
            complete_cache = SingleFlightLRU[int](512 << 20, lambda weight: weight)
            prefix_cache = SingleFlightLRU[int](capacity << 20, lambda weight: weight)
            for command in commands:
                _, status = complete_cache.get_or_compute(command, lambda: (result_weights[command], True))
                if status == "hit":
                    continue
                corpus_token, plan = engine.classify_command(command)
                if corpus_token is None or not isinstance(plan, Plan) or plan.strategy != Strategy.HEAD or len(plan.stages) < 3:
                    continue
                key = coordinator._normalize_first_stage(plan.stages[0].raw, corpus_token)
                if key in prefix_weights:
                    prefix_cache.get_or_compute(key, lambda: (prefix_weights[key], True))
            profiles.append({"cache_mb": capacity, **prefix_cache.info()})
        summary["capacity_simulation"] = profiles
        summary["measured_unique_prefix_bytes"] = sum(prefix_weights.values())
    print(json.dumps(summary), flush=True)
    return summary, [(result[1], result[2]) for result in results]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--shard-dir", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=2048)
    parser.add_argument("--clients", type=int, default=32)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[4])
    parser.add_argument("--cache-mb", type=int, nargs="+", default=[512])
    parser.add_argument("--entry-mb", type=int, default=16)
    parser.add_argument("--shard-workers", type=int, default=4)
    parser.add_argument("--literal-index-mb", type=int, default=1024)
    parser.add_argument("--gpu-devices", help="compare the CPU index with a restricted GPU daemon backend")
    parser.add_argument("--sample-seed", type=int, help="sample distinct commands across the full log")
    parser.add_argument("--compare-unindexed", action="store_true",
                        help="first replay using bounded shard scans as the output reference")
    parser.add_argument("--profile-capacities", type=int, nargs="*", default=[])
    args = parser.parse_args()
    if args.queries < 1 or args.clients < 1:
        parser.error("queries and clients must be positive")
    if args.gpu_devices is not None:
        if JAIL not in os.environ:
            parser.error("GPU replay requires HISEARCH_SEARCH_JAIL")
        if args.compare_unindexed or args.profile_capacities:
            parser.error("GPU replay compares against the indexed CPU baseline only")
    os.environ["HISEARCH_TOOL_MAX_OUTPUT_BYTES"] = "65536"
    with args.log.open() as stream:
        if args.sample_seed is None:
            commands = [json.loads(line)["command"] for _, line in zip(range(args.queries), stream)]
        else:
            unique = list(dict.fromkeys(json.loads(line)["command"] for line in stream))
            commands = random.Random(args.sample_seed).sample(unique, min(args.queries, len(unique)))
    engine = ShardedSearchEngine(shard_dir=args.shard_dir, fallback_corpus_file=args.corpus,
                                 timeout=30 if args.gpu_devices is not None else 180,
                                 shard_workers=args.shard_workers)
    print("Warming corpus page cache...", flush=True)
    engine.warm_cache()
    summaries = []
    reference = None
    cache = 512 if args.sample_seed is None else 0
    if args.compare_unindexed:
        summary, reference = replay(engine, commands, args.concurrency[0], args.cache_mb[0],
                                    args.clients, entry_mb=args.entry_mb, result_cache_mb=cache)
        summaries.append(summary)
    started = time.monotonic()
    engine.build_literal_index(args.literal_index_mb << 20)
    setup_seconds = time.monotonic() - started
    if args.gpu_devices is not None:
        if engine.literal_index is None:
            raise RuntimeError("GPU replay requires a built literal index")
        baseline, reference = replay(engine, commands, args.concurrency[0], args.cache_mb[0],
                                     args.clients, entry_mb=args.entry_mb, result_cache_mb=cache)
        baseline["index_setup_seconds"] = setup_seconds
        summaries.append(baseline)
        started = time.monotonic()
        engine.build_gpu_index([int(device) for device in args.gpu_devices.split(",")])
        gpu_setup = time.monotonic() - started
    for concurrency in args.concurrency:
        for cache_mb in args.cache_mb:
            print(f"Replaying {len(commands)} queries: concurrency={concurrency}, cache={cache_mb} MiB", flush=True)
            summary, results = replay(engine, commands, concurrency, cache_mb, args.clients,
                                      args.profile_capacities, args.entry_mb, cache)
            if args.gpu_devices is not None:
                summary["gpu_setup_seconds"] = gpu_setup
                summary["gpu_devices"] = args.gpu_devices
                summary["sample_seed"] = args.sample_seed
            summary["index_setup_seconds"] = setup_seconds
            if reference is None:
                reference = results
            summary["result_mismatches"] = sum(actual != expected for actual, expected in zip(results, reference))
            summaries.append(summary)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(summaries, indent=2) + "\n")
    if args.gpu_devices is not None and any(
        row.get("result_mismatches") or row["failed_queries"] for row in summaries
    ):
        raise SystemExit("GPU replay has mismatches or failed queries")


if __name__ == "__main__":
    main()
