# Retrieval environment and inference utilities

The hybrid SFT and RL paths share `retrieval_env/`: tool schemas, dense HTTP
client, original corpus lookup, candidate sessions, scoped shell execution,
and preflight checks. `parallel_search/` implements full-corpus sharding,
execution, daemon/client communication, caching, and process cleanup.

The legacy `run.py`, `agent.py`, and `run_inference.sh` are shell-only utilities
inherited from GrepSeek. They do not provide the hybrid policy evaluation
protocol. Use the validation-only training agent described in
[rl/README.md](../rl/README.md) to evaluate hybrid models.

The Python `grepseek` package lives in `rl/`. From the repository root:

```bash
export PYTHONPATH="$PWD:$PWD/rl:$PWD/verl:${PYTHONPATH:-}"
python -m inference.retrieval_env.preflight --health-only
python -m unittest discover -s inference/parallel_search/tests -v
```

The first command checks an already-running dense endpoint. Unit tests create
temporary synthetic corpora and local processes; they do not search the full
Wikipedia snapshot or start policy training.

## Full-corpus search settings

The RL launcher gives the daemon a 1,024 MiB budget for a read-only literal
index. A C11 compiler named `cc` builds the helper in a temporary directory.
The index supports selected fixed-string pipelines on immutable, LF-terminated
ASCII shards. It verifies candidate matches against the original lines.
Unsupported queries use the regular search path. If compilation or index
construction fails, the daemon falls back to bounded shard scans. Set
`GREPSEEK_SEARCH_LITERAL_INDEX_MB=0` to disable the index in `rl/run_rl.sh`.

`GREPSEEK_SEARCH_MAX_INFLIGHT` limits concurrent queries and
`GREPSEEK_SEARCH_SHARD_WORKERS` bounds parallel shard pipelines per query.
The default limits are four and four. The 120-step launcher sets eight and
one and fixes the index budget at 1,024 MiB. On Linux, an optional
`GREPSEEK_SEARCH_CPU_LIST` restricts the search daemon and its descendants
via `taskset`. Use CPUs available to the job. Full-corpus requests can share
work while candidate files stay isolated within each rollout.
