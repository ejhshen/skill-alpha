#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

: "${CONTAINER_NAME:?Set CONTAINER_NAME in .env}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES in .env}"
: "${MODEL_PATH:?Set MODEL_PATH to the initial actor checkpoint}"
: "${TRAIN_FILE:?Set TRAIN_FILE to an RL query Parquet file}"
: "${VAL_FILE:?Set VAL_FILE to an RL validation Parquet file}"
: "${OPENAI_BASE_URL:?Set OPENAI_BASE_URL for the judge/verifier}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY for the judge/verifier}"
: "${SKILL_ALPHA_RL_WORKER_MODEL:?Set SKILL_ALPHA_RL_WORKER_MODEL}"
: "${TRANSITION_VERIFIER_MODEL:?Set TRANSITION_VERIFIER_MODEL}"

CONTAINER_PROJECT_ROOT="${CONTAINER_PROJECT_ROOT:-/workspace/skill-alpha}"
RUN_ID="${RUN_ID:-skill_alpha_grpo_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-/outputs/skill-alpha/checkpoints/${RUN_ID}}"
SKILL_ALPHA_RL_CACHE_ROOT="${SKILL_ALPHA_RL_CACHE_ROOT:-/outputs/skill-alpha/rl_cache/${RUN_ID}}"
SKILL_ALPHA_RL_WORKER_BASE_URL="${SKILL_ALPHA_RL_WORKER_BASE_URL:-${OPENAI_BASE_URL}}"
SKILL_ALPHA_RL_WORKER_API_KEY="${SKILL_ALPHA_RL_WORKER_API_KEY:-${OPENAI_API_KEY}}"
N_GPUS="${N_GPUS:-$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")}"
RAY_NUM_CPUS="${RAY_NUM_CPUS:-64}"

docker exec -i \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  -e PYTHONPATH="${CONTAINER_PROJECT_ROOT}:${CONTAINER_PROJECT_ROOT}/src" \
  -e OPENAI_BASE_URL="${OPENAI_BASE_URL}" \
  -e OPENAI_API_KEY="${OPENAI_API_KEY}" \
  -e SKILL_ALPHA_RL_WORKER_BASE_URL="${SKILL_ALPHA_RL_WORKER_BASE_URL}" \
  -e SKILL_ALPHA_RL_WORKER_API_KEY="${SKILL_ALPHA_RL_WORKER_API_KEY}" \
  -e SKILL_ALPHA_RL_WORKER_MODEL="${SKILL_ALPHA_RL_WORKER_MODEL}" \
  -e CL_BENCH_JUDGE_MODEL="${CL_BENCH_JUDGE_MODEL:-${TRANSITION_VERIFIER_MODEL}}" \
  -e CL_BENCH_FALLBACK_JUDGE_MODELS="${CL_BENCH_FALLBACK_JUDGE_MODELS:-}" \
  -e TRANSITION_VERIFIER_MODEL="${TRANSITION_VERIFIER_MODEL}" \
  -e OPENAI_MAX_RETRIES="${OPENAI_MAX_RETRIES:-12}" \
  -e OPENAI_MAX_RETRY_SLEEP_SEC="${OPENAI_MAX_RETRY_SLEEP_SEC:-300}" \
  -e TAU2_NL_ASSERTION_MODEL="${TAU2_NL_ASSERTION_MODEL:-${TRANSITION_VERIFIER_MODEL}}" \
  -e TAU2_USER_MODEL="${TAU2_USER_MODEL:-${SKILL_ALPHA_RL_WORKER_MODEL}}" \
  -e CL_BENCH_PATH="${CL_BENCH_PATH:-/datasets/cl_bench/CL-bench.jsonl}" \
  -e SPREADSHEET_ROOT="${SPREADSHEET_ROOT:-/datasets/spreadsheetbench}" \
  -e SPREADSHEET_BENCH_TAR="${SPREADSHEET_BENCH_TAR:-/datasets/spreadsheetbench/data/spreadsheetbench_verified_400.tar.gz}" \
  -e TAU2_REPO_ROOT="${TAU2_REPO_ROOT:-/datasets/tau2-bench}" \
  -e TAU2_SRC="${TAU2_SRC:-/datasets/tau2-bench/src}" \
  -e TAU2_DOMAINS_DIR="${TAU2_DOMAINS_DIR:-/datasets/tau2-bench/data/tau2/domains}" \
  -e SKILL_ALPHA_RL_CACHE_ROOT="${SKILL_ALPHA_RL_CACHE_ROOT}" \
  -e SKILL_ALPHA_RL_REWARD_MODE="${SKILL_ALPHA_RL_REWARD_MODE:-transition_compare}" \
  -e SKILL_ALPHA_RL_EXPERIENCE_EVAL_WORKERS="${SKILL_ALPHA_RL_EXPERIENCE_EVAL_WORKERS:-8}" \
  -e SKILL_ALPHA_RL_EVAL_TASK_TIMEOUT_SEC="${SKILL_ALPHA_RL_EVAL_TASK_TIMEOUT_SEC:-300}" \
  -e SKILL_ALPHA_MAX_SKILL_CHARS="${SKILL_ALPHA_MAX_SKILL_CHARS:-48000}" \
  -e SPREADSHEET_ACTION_TIMEOUT_SEC="${SPREADSHEET_ACTION_TIMEOUT_SEC:-60}" \
  -e SPREADSHEET_MAX_TURNS="${SPREADSHEET_MAX_TURNS:-50}" \
  -e TAU2_MAX_STEPS="${TAU2_MAX_STEPS:-50}" \
  -e RL_TOTAL_TRAINING_STEPS="${RL_TOTAL_TRAINING_STEPS:-0}" \
  -e RL_TRAIN_BATCH_SIZE="${RL_TRAIN_BATCH_SIZE:-8}" \
  -e RL_MAX_PROMPT_LENGTH="${RL_MAX_PROMPT_LENGTH:-8192}" \
  -e RL_MAX_RESPONSE_LENGTH="${RL_MAX_RESPONSE_LENGTH:-32768}" \
  -e RL_MAX_MODEL_LEN="${RL_MAX_MODEL_LEN:-40960}" \
  -e RL_LEARNING_RATE="${RL_LEARNING_RATE:-5e-7}" \
  -e RL_ENTROPY_COEFF="${RL_ENTROPY_COEFF:-0.001}" \
  -e RL_GPU_MEMORY_UTILIZATION="${RL_GPU_MEMORY_UTILIZATION:-0.35}" \
  -e RL_ROLLOUT_N="${RL_ROLLOUT_N:-8}" \
  -e RL_TEMPERATURE="${RL_TEMPERATURE:-1.0}" \
  -e RL_ROLLOUT_MAX_NUM_SEQS="${RL_ROLLOUT_MAX_NUM_SEQS:-16}" \
  -e RL_REWARD_WORKERS="${RL_REWARD_WORKERS:-8}" \
  -e RL_SAVE_FREQ="${RL_SAVE_FREQ:-20}" \
  -e RL_TOTAL_EPOCHS="${RL_TOTAL_EPOCHS:-1}" \
  "${CONTAINER_NAME}" bash -s -- \
  "${CONTAINER_PROJECT_ROOT}" "${MODEL_PATH}" "${TRAIN_FILE}" "${VAL_FILE}" \
  "${OUTPUT_DIR}" "${RUN_ID}" "${RAY_NUM_CPUS}" "${N_GPUS}" <<'INNER_EOF'
set -euo pipefail

PROJECT_ROOT="$1"
MODEL_PATH="$2"
TRAIN_FILE="$3"
VAL_FILE="$4"
OUTPUT_DIR="$5"
RUN_ID="$6"
RAY_NUM_CPUS="$7"
N_GPUS="$8"

for path in "${MODEL_PATH}" "${TRAIN_FILE}" "${VAL_FILE}"; do
  [[ -e "${path}" ]] || { echo "Missing container path: ${path}" >&2; exit 2; }
done

cd "${PROJECT_ROOT}"
bash training/check_imports.sh
mkdir -p "${OUTPUT_DIR}" "${SKILL_ALPHA_RL_CACHE_ROOT}"
export HYDRA_FULL_ERROR=1

EXTRA_STEPS=()
if [[ "${RL_TOTAL_TRAINING_STEPS:-0}" != "0" ]]; then
  EXTRA_STEPS+=(trainer.total_training_steps="${RL_TOTAL_TRAINING_STEPS}")
fi

python3 -m skill_alpha_rl.main_ppo \
  ray_kwargs.ray_init.num_cpus="${RAY_NUM_CPUS}" \
  algorithm.adv_estimator=grpo \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.prompt_key=prompt \
  data.train_batch_size="${RL_TRAIN_BATCH_SIZE:-8}" \
  data.max_prompt_length="${RL_MAX_PROMPT_LENGTH:-8192}" \
  data.max_response_length="${RL_MAX_RESPONSE_LENGTH:-32768}" \
  data.filter_overlong_prompts=True \
  data.truncation=left \
  data.return_raw_chat=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr="${RL_LEARNING_RATE:-5e-7}" \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.05 \
  actor_rollout_ref.actor.ppo_mini_batch_size="${RL_TRAIN_BATCH_SIZE:-8}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff="${RL_ENTROPY_COEFF:-0.001}" \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.rollout.prompt_length="${RL_MAX_PROMPT_LENGTH:-8192}" \
  actor_rollout_ref.rollout.response_length="${RL_MAX_RESPONSE_LENGTH:-32768}" \
  actor_rollout_ref.rollout.max_model_len="${RL_MAX_MODEL_LEN:-40960}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name=sglang \
  actor_rollout_ref.rollout.gpu_memory_utilization="${RL_GPU_MEMORY_UTILIZATION:-0.35}" \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.n="${RL_ROLLOUT_N:-8}" \
  actor_rollout_ref.rollout.temperature="${RL_TEMPERATURE:-1.0}" \
  actor_rollout_ref.rollout.max_num_seqs="${RL_ROLLOUT_MAX_NUM_SEQS:-16}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  algorithm.use_kl_in_reward=False \
  reward_model.enable=False \
  reward_model.use_reward_loop=True \
  reward_model.num_workers="${RL_REWARD_WORKERS:-8}" \
  reward_model.reward_manager.source=importlib \
  reward_model.reward_manager.name=SkillAlphaRewardManager \
  reward_model.reward_manager.module.path="${PROJECT_ROOT}/src/skill_alpha_rl/reward_manager.py" \
  reward_model.reward_manager.module.name=SkillAlphaRewardManager \
  trainer.critic_warmup=0 \
  trainer.logger='[console]' \
  trainer.project_name=skill-alpha-rl \
  trainer.experiment_name="${RUN_ID}" \
  trainer.n_gpus_per_node="${N_GPUS}" \
  trainer.nnodes=1 \
  trainer.save_freq="${RL_SAVE_FREQ:-20}" \
  trainer.test_freq=-1 \
  trainer.total_epochs="${RL_TOTAL_EPOCHS:-1}" \
  trainer.val_before_train=False \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  "${EXTRA_STEPS[@]}"
INNER_EOF
