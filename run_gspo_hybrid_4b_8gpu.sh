#!/usr/bin/env bash
# Modified for HiSearch; see root docs/PROVENANCE.md for local changes.
# Qwen3.5-4B: the reference hybrid GSPO recipe on one eight-GPU node.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${SCRIPT_DIR}"
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NPROC=8 ULYSSES_SP=2 RAY_ADDRESS=local
export GREPSEEK_STOP_JUDGE_ENABLED=0
export GREPSEEK_EXPERIMENT_NAME_EXPLICIT=1
: "${GREPSEEK_MODEL_PATH:?set the merged 4B SFT checkpoint}"
: "${GREPSEEK_EXPERIMENT_NAME:?set a fresh experiment name}"
export GREPSEEK_OUTPUT_DIR="${GREPSEEK_OUTPUT_DIR:-${SCRIPT_DIR}/checkpoints/rl/${GREPSEEK_EXPERIMENT_NAME}}"
export GREPSEEK_CORPUS_ROOT="${GREPSEEK_CORPUS_ROOT:-${SCRIPT_DIR}/data/wiki_18_corpus}"
export GREPSEEK_SEARCH_SHARD_DIR="${GREPSEEK_SEARCH_SHARD_DIR:-${GREPSEEK_CORPUS_ROOT}/.grepseek_shards_${GREPSEEK_SEARCH_SHARDS:-32}}"
export GREPSEEK_SEARCH_FIRST_STAGE_CACHE_MB="${GREPSEEK_SEARCH_FIRST_STAGE_CACHE_MB:-512}"
export GREPSEEK_DENSE_URL="${GREPSEEK_DENSE_URL:-http://127.0.0.1:8000/retrieve}"
export GREPSEEK_TRAIN_FILES="${GREPSEEK_TRAIN_FILES:-data/rl/nq_hotpot/train.jsonl}"
export GREPSEEK_VAL_FILES="${GREPSEEK_VAL_FILES:-data/rl/flashrag_7bench/val.jsonl}"
unset PYTORCH_CUDA_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:False
if pgrep -x raylet >/dev/null || pgrep -x gcs_server >/dev/null; then
  echo 'error: an existing Ray cluster is running' >&2
  exit 2
fi
bash run_gspo_hybrid.sh \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 \
  trainer.val_before_train=true trainer.total_training_steps=200 \
  trainer.save_freq=40 trainer.test_freq=40 \
  trainer.keep_latest_and_best_checkpoint=false \
  actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  custom_reward_function.name=grepseek_reward \
  custom_reward_function.reward_kwargs.enable_length_decay=false \
  custom_reward_function.reward_kwargs.enable_penalty_warmup=false \
  "$@"
