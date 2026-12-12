#!/usr/bin/env bash
# Modified for HiSearch; see root docs/PROVENANCE.md for local changes.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "${SCRIPT_DIR}"
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi

export GREPSEEK_ROOT="${SCRIPT_DIR}"
export PYTHONPATH="${SCRIPT_DIR}:${SCRIPT_DIR}/rl:${SCRIPT_DIR}/verl:${PYTHONPATH:-}"
export GREPSEEK_MODEL_PATH="${GREPSEEK_MODEL_PATH:-${SCRIPT_DIR}/models/sft}"
export GREPSEEK_CORPUS_ROOT="${GREPSEEK_CORPUS_ROOT:-${SCRIPT_DIR}/data/wiki_18_corpus}"
export GREPSEEK_SEARCH_ENGINE=none
export GREPSEEK_VAL_FILES="${GREPSEEK_VAL_FILES:-${SCRIPT_DIR}/data/rl/flashrag_7bench/val.jsonl}"
export GREPSEEK_RUBRIC_API_KEY="${GREPSEEK_RUBRIC_API_KEY:-local-no-auth}"
export GREPSEEK_RUBRIC_INITIAL_PATH="${GREPSEEK_RUBRIC_INITIAL_PATH:-${SCRIPT_DIR}/rl/grepseek/trainer/config/rubric/initial_rubrics.json}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export NPROC=4 ULYSSES_SP=2 RAY_ADDRESS=local
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 TOKENIZERS_PARALLELISM=false
unset PYTORCH_CUDA_ALLOC_CONF
export PYTORCH_ALLOC_CONF=expandable_segments:False
unset WANDB_API_KEY WANDB_ENTITY WANDB_RUN_ID WANDB_RESUME GREPSEEK_STOP_JUDGE_ENABLED

: "${GREPSEEK_TRAIN_FILES:?set the run-specific training JSONL}"
: "${GREPSEEK_EXPERIMENT_NAME:?set a fresh experiment name}"
export GREPSEEK_OUTPUT_DIR="${GREPSEEK_OUTPUT_DIR:-${SCRIPT_DIR}/checkpoints/rl/${GREPSEEK_EXPERIMENT_NAME}}"

run_args=()
case "${1:-}" in
  --reference-rollouts)
    run_args=(trainer.val_only=true +trainer.export_rubric_reference=true
              data.val_batch_size=64 actor_rollout_ref.rollout.val_kwargs.n=2
              actor_rollout_ref.rollout.val_kwargs.do_sample=true actor_rollout_ref.rollout.val_kwargs.temperature=1.0)
    ;;
  --train)
    : "${GREPSEEK_RUBRIC_CALIBRATION_PATH:?set the training-only reference panel}"
    python rl/rubric_workflow.py check --initial "${GREPSEEK_RUBRIC_INITIAL_PATH}" \
      --calibration "${GREPSEEK_RUBRIC_CALIBRATION_PATH}" --require-calibration --live
    ;;
  *)
    echo "usage: run_gspo_dense_rubric.sh --reference-rollouts | --train" >&2
    exit 2
    ;;
esac

if [[ -e "${GREPSEEK_OUTPUT_DIR}" || -L "${GREPSEEK_OUTPUT_DIR}" ]]; then
  echo "error: experiment output already exists: ${GREPSEEK_OUTPUT_DIR}" >&2
  exit 2
fi
if pgrep -x raylet >/dev/null || pgrep -x gcs_server >/dev/null; then
  echo "error: a Ray cluster is already running" >&2
  exit 2
fi
python -m inference.retrieval_env.preflight --retrieval-mode dense

exec bash rl/run_rl.sh \
  trainer.nnodes=1 trainer.total_training_steps=200 trainer.total_epochs=4 \
  trainer.val_before_train=true trainer.resume_mode=disable trainer.save_freq=40 trainer.test_freq=40 \
  +trainer.keep_latest_and_best_checkpoint=false \
  "data.custom_cls.path=${SCRIPT_DIR}/rl/grepseek/trainer/verl_integration/hybrid_dataset.py" \
  data.custom_cls.name=DenseOnlyDataset data.train_batch_size=256 \
  "data.system_prompt_path=${SCRIPT_DIR}/rl/prompts/system_prompt_dense.txt" \
  "data.tool_spec_template_path=${SCRIPT_DIR}/rl/prompts/tool_spec_template_hybrid.txt" \
  "actor_rollout_ref.rollout.multi_turn.tool_config_path=${SCRIPT_DIR}/rl/grepseek/trainer/config/tools/search_tools_dense.yaml" \
  actor_rollout_ref.rollout.agent.default_agent_loop=grepseek_hybrid_tool_limit_invalid_agent \
  "actor_rollout_ref.rollout.agent.agent_loop_config_path=${SCRIPT_DIR}/rl/grepseek/trainer/config/agent_loops_hybrid_tool_limit_invalid.yaml" \
  actor_rollout_ref.rollout.agent.num_workers=2 actor_rollout_ref.rollout.n=5 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 actor_rollout_ref.rollout.enforce_eager=false \
  "actor_rollout_ref.rollout.gpu_memory_utilization=${GREPSEEK_POLICY_ROLLOUT_GPU_UTIL:-0.65}" \
  actor_rollout_ref.rollout.max_num_seqs=64 actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384 \
  actor_rollout_ref.actor.fsdp_config.param_offload=false actor_rollout_ref.actor.fsdp_config.optimizer_offload=false \
  actor_rollout_ref.actor.policy_loss.loss_mode=gspo actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean \
  actor_rollout_ref.actor.clip_ratio_low=0.20 actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.use_kl_loss=true actor_rollout_ref.actor.kl_loss_coef=0.001 \
  custom_reward_function.name=grepseek_reward custom_reward_function.reward_kwargs.reward_metric=f1 \
  custom_reward_function.reward_kwargs.enable_length_decay=false custom_reward_function.reward_kwargs.enable_penalty_warmup=false \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false \
  algorithm.filter_groups.enable=true algorithm.filter_groups.metric=seq_reward \
  algorithm.rubric.enabled=true algorithm.rubric.per_item_reward=0.1 \
  "algorithm.rubric.judge.concurrency=${GREPSEEK_RUBRIC_CONCURRENCY:-32}" \
  "algorithm.rubric.judge.timeout=${GREPSEEK_RUBRIC_TIMEOUT:-180}" \
  algorithm.rubric.judge.evidence_mode=spans \
  algorithm.rubric.judge.maintenance_token_budget=true \
  algorithm.stop_control.enabled=false algorithm.answer_body_gate.enabled=false algorithm.route_efficiency.enabled=false \
  ray_kwargs.ray_init.num_cpus=32 \
  "${run_args[@]}"
