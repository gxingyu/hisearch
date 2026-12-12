#!/usr/bin/env bash
# Modified for HiSearch; see root docs/PROVENANCE.md for local changes.
# Qwen3.5-4B native dual-tool profile. Default to evaluation, pass
# trainer.val_only=false explicitly to use the same rollout policy for GSPO.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export GREPSEEK_CORPUS_ROOT="${GREPSEEK_CORPUS_ROOT:-${SCRIPT_DIR}/data/wiki_18_corpus}"
export GREPSEEK_SEARCH_SHARD_DIR="${GREPSEEK_SEARCH_SHARD_DIR:-${GREPSEEK_CORPUS_ROOT}/.grepseek_shards_${GREPSEEK_SEARCH_SHARDS:-32}}"
exec bash "${SCRIPT_DIR}/run_gspo_hybrid_4b_native_nosft_8gpu_tool_limit_invalid.sh" \
  trainer.val_only=true data.val_batch_size=256 \
  actor_rollout_ref.rollout.agent.default_agent_loop=grepseek_hybrid_native_optimized_agent \
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=${SCRIPT_DIR}/rl/grepseek/trainer/config/agent_loops_hybrid_native_optimized.yaml" \
  "$@"
