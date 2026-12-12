#!/usr/bin/env bash
# Modified for HiSearch; see root docs/PROVENANCE.md for local changes.
# Qwen3.5-4B, one 8-GPU node. The supervisor owns only this run and its descendants.
set -Eeuo pipefail
cd "$(dirname "$(realpath "$0")")"
if [[ -f .venv/bin/activate ]]; then
  source .venv/bin/activate
fi
export GREPSEEK_EXPERIMENT_NAME="${GREPSEEK_EXPERIMENT_NAME:-qwen35-4b-grpo120-hybrid-outcome-format-8gpu-$(date +%Y%m%d-%H%M%S)}"
export GREPSEEK_OUTPUT_DIR="${GREPSEEK_OUTPUT_DIR:-$PWD/checkpoints/rl/$GREPSEEK_EXPERIMENT_NAME}"
audit="$PWD/outputs/analysis/$GREPSEEK_EXPERIMENT_NAME"
mkdir -p "$audit"
[[ ! -e "$GREPSEEK_OUTPUT_DIR" && ! -e "$audit/started_at" ]] || { echo "Experiment exists" >&2; exit 2; }
export GREPSEEK_CORPUS_ROOT="${GREPSEEK_CORPUS_ROOT:-$PWD/data/wiki_18_corpus}"
export GREPSEEK_DENSE_DATA_ROOT="${GREPSEEK_DENSE_DATA_ROOT:-$PWD/data/search_r1}"
export GREPSEEK_SEARCH_SHARD_DIR="${GREPSEEK_SEARCH_SHARD_DIR:-$GREPSEEK_CORPUS_ROOT/.grepseek_shards_32}" GREPSEEK_SEARCH_SHARDS=32
export GREPSEEK_SEARCH_ENGINE=daemon GREPSEEK_SEARCH_EXTERNAL_DAEMON=0 GREPSEEK_SEARCH_LITERAL_INDEX_MB=1024
export GREPSEEK_SEARCH_MAX_INFLIGHT=8 GREPSEEK_SEARCH_SHARD_WORKERS=1 GREPSEEK_SEARCH_TIMEOUT=180
export GREPSEEK_SEARCH_RESULT_CACHE_MB=512 GREPSEEK_SEARCH_FIRST_STAGE_CACHE_MB=512
export GREPSEEK_SEARCH_FIRST_STAGE_MAX_ENTRY_MB=16 GREPSEEK_TOOL_MAX_OUTPUT_BYTES=65536
if [[ -n "${GREPSEEK_SEARCH_CPU_LIST:-}" ]]; then
  taskset --cpu-list "$GREPSEEK_SEARCH_CPU_LIST" true
fi
export GREPSEEK_VAL_MAX_SAMPLES=-1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 RAY_USAGE_STATS_ENABLED=0
unset WANDB_API_KEY WANDB_RUN_ID WANDB_RESUME GREPSEEK_WANDB_RUN_ID GREPSEEK_WANDB_RUN_NAME
unset GREPSEEK_RESUME_FROM_PATH GREPSEEK_STOP_JUDGE_CONFIG
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export NO_PROXY='*' no_proxy='*'
export RAY_TMPDIR="${GREPSEEK_LOCAL_RUN_DIR:-$(mktemp -d /tmp/grpo.XXXXXX)}"
export GREPSEEK_SEARCH_SOCKET="$RAY_TMPDIR/search.sock"
mkdir -p "$RAY_TMPDIR"
printf '%s\n' "$RAY_TMPDIR" > "$audit/local_dir"
# The vendored vanilla loss clamps log-ratios to [-20,20]. A cap above exp(20)
# makes its optional additional negative-advantage dual clipping inactive.
args=(
  trainer.val_only=false trainer.val_before_train=false trainer.resume_mode=disable
  trainer.total_training_steps=120 trainer.test_freq=40 trainer.save_freq=40
  trainer.keep_latest_and_best_checkpoint=false trainer.best_checkpoint.enable=false
  trainer.project_name=hisearch-rl 'trainer.logger=[console]' wandb.enable=false
  "hydra.run.dir=$audit/hydra"
  data.train_batch_size=128 data.val_batch_size=256
  actor_rollout_ref.rollout.n=5 actor_rollout_ref.rollout.temperature=1.0
  actor_rollout_ref.rollout.val_kwargs.n=1 actor_rollout_ref.rollout.val_kwargs.do_sample=false
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_epochs=1
  actor_rollout_ref.actor.optim.lr=2.0e-6 actor_rollout_ref.actor.optim.lr_warmup_steps=6
  algorithm.adv_estimator=grpo algorithm.norm_adv_by_std_in_grpo=true
  actor_rollout_ref.actor.policy_loss.loss_mode=vanilla
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean
  actor_rollout_ref.actor.clip_ratio=0.2 actor_rollout_ref.actor.clip_ratio_low=0.2
  actor_rollout_ref.actor.clip_ratio_high=0.2 actor_rollout_ref.actor.clip_ratio_c=1000000000.0
  actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.kl_loss_coef=0.0
  actor_rollout_ref.actor.entropy_coeff=0.0 algorithm.use_kl_in_reward=false
  algorithm.filter_groups.enable=false algorithm.rubric.enabled=false
  algorithm.answer_body_gate.enabled=false algorithm.route_efficiency.enabled=false
  algorithm.stop_control.enabled=false custom_reward_function.name=grepseek_reward
  custom_reward_function.reward_kwargs.reward_metric=f1
  custom_reward_function.reward_kwargs.format_penalty=1.0
  custom_reward_function.reward_kwargs.enable_length_decay=false
  custom_reward_function.reward_kwargs.enable_penalty_warmup=false
)
printf '%s\n' "${args[@]}" > "$audit/overrides.txt"
exec python rl/guard_training.py "$audit" "$GREPSEEK_OUTPUT_DIR" -- \
    bash run_gspo_hybrid_4b_native_optimized.sh "${args[@]}"
