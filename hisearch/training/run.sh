#!/usr/bin/env bash
# Modified for HiSearch. See NOTICE.
set -euo pipefail
REPO_ROOT="$PWD"
root_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s/%s\n' "${REPO_ROOT}" "$1" ;;
  esac
}
export HISEARCH_ROOT="${REPO_ROOT}"

# --- verl + hisearch on PYTHONPATH (both used via PYTHONPATH, not pip-installed) ---
VERL_DIR="${VERL_DIR:-${REPO_ROOT}/third_party/verl}"
if [[ ! -d "${VERL_DIR}/verl/trainer" ]]; then
  echo "error: vendored verl not found at ${VERL_DIR} (expected ${VERL_DIR}/verl/trainer)" >&2
  exit 1
fi
export PYTHONPATH="${REPO_ROOT}:${VERL_DIR}:${PYTHONPATH:-}"

# --- caches (keep off the home directory) ---
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
mkdir -p "${HF_HUB_CACHE}"
# Triton autotuner races across Ray/torchrun workers on shared filesystems; pin
# it to local scratch (override TRITON_CACHE_DIR for node-local disk).
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/triton_$$}"
mkdir -p "${TRITON_CACHE_DIR}"
# CUDA allocator: do NOT set expandable_segments for RL. vLLM's CuMemAllocator
# (the hybrid-engine memory pool that swaps weights between FSDP-train and vLLM
# rollout) is incompatible with it and crashes the rollout engine with
# "Expandable segments are not compatible with memory pool" (pytorch #147851).
export TOKENIZERS_PARALLELISM=true

# --- required paths ---
: "${HISEARCH_TRAIN_FILES:?set HISEARCH_TRAIN_FILES to the RL train JSONL}"
: "${HISEARCH_VAL_FILES:=data/rl/hisearch/validation.jsonl}"
HISEARCH_CORPUS_ROOT="${HISEARCH_CORPUS_ROOT:-${REPO_ROOT}/data/wiki_18_corpus}"
HISEARCH_TRAIN_FILES="$(root_path "${HISEARCH_TRAIN_FILES}")"
HISEARCH_VAL_FILES="$(root_path "${HISEARCH_VAL_FILES}")"
HISEARCH_CORPUS_ROOT="$(root_path "${HISEARCH_CORPUS_ROOT}")"
export HISEARCH_TRAIN_FILES HISEARCH_VAL_FILES
# The search tool reads VERL_TOOL_CORPUS_ROOT directly (takes precedence over the
# yaml corpus_root). It expects ${HISEARCH_CORPUS_ROOT}/wiki_corpus.jsonl to exist.
export VERL_TOOL_CORPUS_ROOT="${HISEARCH_CORPUS_ROOT}"
if [[ ! -f "${VERL_TOOL_CORPUS_ROOT}/wiki_corpus.jsonl" ]]; then
  echo "error: ${VERL_TOOL_CORPUS_ROOT}/wiki_corpus.jsonl not found." >&2
  echo "       Download it with scripts/prepare_corpus.sh (see README)." >&2
  exit 1
fi

HISEARCH_SEARCH_ENGINE="${HISEARCH_SEARCH_ENGINE:-daemon}"
HISEARCH_SEARCH_SHARDS="${HISEARCH_SEARCH_SHARDS:-32}"
HISEARCH_SEARCH_SHARD_DIR="${HISEARCH_SEARCH_SHARD_DIR:-${HISEARCH_CORPUS_ROOT}/.hisearch_shards_${HISEARCH_SEARCH_SHARDS}}"
HISEARCH_SEARCH_SOCKET="${HISEARCH_SEARCH_SOCKET:-${HISEARCH_TMP_ROOT:-/tmp}/hisearch_search_${USER:-user}_$$.sock}"
HISEARCH_SEARCH_MAX_INFLIGHT="${HISEARCH_SEARCH_MAX_INFLIGHT:-4}"
HISEARCH_SEARCH_SHARD_WORKERS="${HISEARCH_SEARCH_SHARD_WORKERS:-4}"
HISEARCH_SEARCH_LITERAL_INDEX_MB="${HISEARCH_SEARCH_LITERAL_INDEX_MB:-1024}"
HISEARCH_SEARCH_TIMEOUT="${HISEARCH_SEARCH_TIMEOUT:-180}"
HISEARCH_SEARCH_WARMUP="${HISEARCH_SEARCH_WARMUP:-1}"
HISEARCH_SEARCH_RESULT_CACHE_MB="${HISEARCH_SEARCH_RESULT_CACHE_MB:-512}"
HISEARCH_SEARCH_FIRST_STAGE_CACHE_MB="${HISEARCH_SEARCH_FIRST_STAGE_CACHE_MB:-512}"
HISEARCH_SEARCH_FIRST_STAGE_MAX_ENTRY_MB="${HISEARCH_SEARCH_FIRST_STAGE_MAX_ENTRY_MB:-16}"
export HISEARCH_TOOL_MAX_OUTPUT_BYTES="${HISEARCH_TOOL_MAX_OUTPUT_BYTES:-65536}"
HISEARCH_TEST_FREQ="${HISEARCH_TEST_FREQ:-40}"
HISEARCH_VAL_MAX_SAMPLES="${HISEARCH_VAL_MAX_SAMPLES:--1}"
HISEARCH_SEARCH_SHARD_DIR="$(root_path "${HISEARCH_SEARCH_SHARD_DIR}")"
export HISEARCH_SEARCH_ENGINE HISEARCH_SEARCH_SHARDS HISEARCH_SEARCH_SHARD_DIR
export HISEARCH_SEARCH_SOCKET HISEARCH_SEARCH_MAX_INFLIGHT HISEARCH_SEARCH_TIMEOUT
export HISEARCH_SEARCH_WARMUP

# --- model / output / GPUs ---
export HISEARCH_MODEL_PATH="${HISEARCH_MODEL_PATH:-${REPO_ROOT}/models/Qwen3.5-4B}"
NPROC="${NPROC:-$(nvidia-smi -L 2>/dev/null | wc -l)}"; NPROC="${NPROC:-4}"
ULYSSES_SP="${ULYSSES_SP:-2}"   # must divide NPROC; sequence parallelism
export HISEARCH_OUTPUT_DIR="${HISEARCH_OUTPUT_DIR:-${REPO_ROOT}/checkpoints/rl/$(date +%Y%m%d-%H%M%S)}"
HISEARCH_OUTPUT_DIR="$(root_path "${HISEARCH_OUTPUT_DIR}")"
export HISEARCH_OUTPUT_DIR
mkdir -p "${HISEARCH_OUTPUT_DIR}"

SEARCH_DAEMON_PID=""
cleanup_search_daemon() {
  if [[ -n "${SEARCH_DAEMON_PID}" ]] && kill -0 "${SEARCH_DAEMON_PID}" 2>/dev/null; then
    kill "${SEARCH_DAEMON_PID}" 2>/dev/null || true
    wait "${SEARCH_DAEMON_PID}" 2>/dev/null || true
  fi
}
trap cleanup_search_daemon EXIT

if [[ "${HISEARCH_SEARCH_ENGINE}" == "daemon" && "${HISEARCH_SEARCH_EXTERNAL_DAEMON:-0}" == "1" ]]; then
  [[ -S "${HISEARCH_SEARCH_SOCKET}" ]] || {
    echo "error: external search daemon socket is missing: ${HISEARCH_SEARCH_SOCKET}" >&2
    exit 1
  }
elif [[ "${HISEARCH_SEARCH_ENGINE}" == "daemon" ]]; then
  if [[ -e "${HISEARCH_SEARCH_SOCKET}" ]]; then
    echo "error: search socket already exists: ${HISEARCH_SEARCH_SOCKET}" >&2
    echo "       set HISEARCH_SEARCH_SOCKET to a fresh path or remove the stale socket." >&2
    exit 1
  fi
  DAEMON_WARMUP_ARGS=()
  if [[ -n "${HISEARCH_SEARCH_GPUS:-}" ]]; then
    : "${HISEARCH_SEARCH_JAIL:?GPU search requires a staged restricted runtime}"
    DAEMON_WARMUP_ARGS+=(--gpu-devices "$HISEARCH_SEARCH_GPUS")
  fi
  [[ "${HISEARCH_SEARCH_WARMUP}" == "1" ]] && DAEMON_WARMUP_ARGS+=(--warmup)
  python -m hisearch.retrieval.shell.sharder \
      --src "${VERL_TOOL_CORPUS_ROOT}/wiki_corpus.jsonl" \
      --dst "${HISEARCH_SEARCH_SHARD_DIR}" \
      --n "${HISEARCH_SEARCH_SHARDS}"
  SEARCH_DAEMON_LOG="${HISEARCH_SEARCH_DAEMON_LOG:-${HISEARCH_OUTPUT_DIR}/search_daemon.log}"
  # Optional CPU affinity applies only to this daemon and the processes it launches.
  SEARCH_AFFINITY=()
  if [[ -n "${HISEARCH_SEARCH_CPU_LIST:-}" ]]; then
    SEARCH_AFFINITY=(taskset --cpu-list "${HISEARCH_SEARCH_CPU_LIST}")
  fi
  "${SEARCH_AFFINITY[@]}" python -m hisearch.retrieval.shell.daemon \
      --socket "${HISEARCH_SEARCH_SOCKET}" \
      --shard_dir "${HISEARCH_SEARCH_SHARD_DIR}" \
      --corpus "${VERL_TOOL_CORPUS_ROOT}/wiki_corpus.jsonl" \
      --timeout "${HISEARCH_SEARCH_TIMEOUT}" \
      --max-inflight-queries "${HISEARCH_SEARCH_MAX_INFLIGHT}" \
      --shard-workers "${HISEARCH_SEARCH_SHARD_WORKERS}" --literal-index-mb "${HISEARCH_SEARCH_LITERAL_INDEX_MB}" \
      --result-cache-mb "${HISEARCH_SEARCH_RESULT_CACHE_MB}" \
      --first-stage-cache-mb "${HISEARCH_SEARCH_FIRST_STAGE_CACHE_MB}" \
      --first-stage-max-entry-mb "${HISEARCH_SEARCH_FIRST_STAGE_MAX_ENTRY_MB}" \
      "${DAEMON_WARMUP_ARGS[@]}" \
      --engine_log "${HISEARCH_OUTPUT_DIR}/search_engine.jsonl" \
      --pid_file "${HISEARCH_OUTPUT_DIR}/search_daemon.pid" \
      >"${SEARCH_DAEMON_LOG}" 2>&1 &
  SEARCH_DAEMON_PID=$!
  # Allow time for the cold page cache and optional literal index.
  for _ in $(seq 1 1800); do
    [[ -S "${HISEARCH_SEARCH_SOCKET}" ]] && break
    if ! kill -0 "${SEARCH_DAEMON_PID}" 2>/dev/null; then
      cat "${SEARCH_DAEMON_LOG}" >&2 || true
      echo "error: search daemon exited before creating its socket" >&2
      exit 1
    fi
    sleep 0.1
  done
  if [[ ! -S "${HISEARCH_SEARCH_SOCKET}" ]]; then
    cat "${SEARCH_DAEMON_LOG}" >&2 || true
    echo "error: timed out waiting for search daemon socket" >&2
    exit 1
  fi
elif [[ "${HISEARCH_SEARCH_ENGINE}" != "none" && "${HISEARCH_SEARCH_ENGINE}" != "off" ]]; then
  echo "error: unsupported HISEARCH_SEARCH_ENGINE=${HISEARCH_SEARCH_ENGINE}" >&2
  exit 1
fi

python -m verl.trainer.main_ppo \
  --config-path "$REPO_ROOT/configs" --config-name "$HISEARCH_CONFIG" \
  "hydra.searchpath=[file://$VERL_DIR/verl/trainer/config]" "$@" 2>&1 | tee -a "$HISEARCH_OUTPUT_DIR/train.log"
