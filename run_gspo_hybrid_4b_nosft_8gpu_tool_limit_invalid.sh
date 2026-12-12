#!/usr/bin/env bash
# Modified for HiSearch; see root docs/PROVENANCE.md for local changes.
# Original tool-limit-invalid recipe, from local Qwen3.5-4B without project SFT.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export GREPSEEK_MODEL_PATH="${GREPSEEK_MODEL_PATH:-${SCRIPT_DIR}/models/Qwen3.5-4B}"
: "${GREPSEEK_EXPERIMENT_NAME:?set a fresh Qwen3.5-4B tool-limit experiment name}"
unset GREPSEEK_WANDB_RUN_ID GREPSEEK_WANDB_RUN_NAME GREPSEEK_RESUME_FROM_PATH WANDB_RUN_ID WANDB_RESUME
exec bash "${SCRIPT_DIR}/run_gspo_hybrid_4b_8gpu.sh" \
  actor_rollout_ref.rollout.agent.default_agent_loop=grepseek_hybrid_tool_limit_invalid_agent \
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=${SCRIPT_DIR}/rl/grepseek/trainer/config/agent_loops_hybrid_tool_limit_invalid.yaml" \
  +wandb.step_metric=training/global_step \
  "$@"
