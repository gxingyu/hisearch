#!/usr/bin/env bash
# Modified for HiSearch; see root docs/PROVENANCE.md for local changes.
# Original Qwen3.5-4B with its native XML tools and the reference GSPO recipe.
set -Eeuo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
exec bash "${SCRIPT_DIR}/run_gspo_hybrid_4b_nosft_8gpu_tool_limit_invalid.sh" \
  trainer.val_only=false \
  data.custom_cls.name=NativeHybridDataset \
  "data.system_prompt_path=${SCRIPT_DIR}/rl/prompts/system_prompt_hybrid_native_rl.txt" \
  actor_rollout_ref.rollout.multi_turn.format=qwen3_coder \
  actor_rollout_ref.rollout.agent.default_agent_loop=grepseek_hybrid_native_tool_limit_invalid_agent \
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=${SCRIPT_DIR}/rl/grepseek/trainer/config/agent_loops_hybrid_native_tool_limit_invalid.yaml" \
  "$@"
