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
: "${MODEL_PATH:?Set MODEL_PATH to a model path visible inside the container}"
: "${TRAIN_FILE:?Set TRAIN_FILE to an SFT Parquet file visible inside the container}"
: "${VAL_FILE:?Set VAL_FILE to an SFT validation Parquet file visible inside the container}"

CONTAINER_PROJECT_ROOT="${CONTAINER_PROJECT_ROOT:-/workspace/skill-alpha}"
RUN_ID="${RUN_ID:-skill_alpha_sft_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_DIR="${OUTPUT_DIR:-/outputs/skill-alpha/checkpoints/${RUN_ID}}"
NPROC="${NPROC:-$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
MAX_LENGTH="${MAX_LENGTH:-65536}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
SAVE_FREQ="${SAVE_FREQ:-200}"
LEARNING_RATE="${LEARNING_RATE:-5e-6}"
ULYSSES_SEQUENCE_PARALLEL_SIZE="${ULYSSES_SEQUENCE_PARALLEL_SIZE:-4}"

docker exec -i \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  -e PYTHONPATH="${CONTAINER_PROJECT_ROOT}:${CONTAINER_PROJECT_ROOT}/src" \
  "${CONTAINER_NAME}" bash -s -- \
  "${CONTAINER_PROJECT_ROOT}" "${MODEL_PATH}" "${TRAIN_FILE}" "${VAL_FILE}" \
  "${OUTPUT_DIR}" "${RUN_ID}" "${NPROC}" "${TRAIN_BATCH_SIZE}" "${MAX_LENGTH}" \
  "${TOTAL_EPOCHS}" "${SAVE_FREQ}" "${LEARNING_RATE}" \
  "${ULYSSES_SEQUENCE_PARALLEL_SIZE}" <<'INNER_EOF'
set -euo pipefail

PROJECT_ROOT="$1"
MODEL_PATH="$2"
TRAIN_FILE="$3"
VAL_FILE="$4"
OUTPUT_DIR="$5"
RUN_ID="$6"
NPROC="$7"
TRAIN_BATCH_SIZE="$8"
MAX_LENGTH="$9"
TOTAL_EPOCHS="${10}"
SAVE_FREQ="${11}"
LEARNING_RATE="${12}"
ULYSSES_SEQUENCE_PARALLEL_SIZE="${13}"

for path in "${MODEL_PATH}" "${TRAIN_FILE}" "${VAL_FILE}"; do
  [[ -e "${path}" ]] || { echo "Missing container path: ${path}" >&2; exit 2; }
done

cd "${PROJECT_ROOT}"
bash training/check_imports.sh
mkdir -p "${OUTPUT_DIR}"
export HYDRA_FULL_ERROR=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

torchrun --standalone --nnodes=1 --nproc_per_node="${NPROC}" \
  -m verl.trainer.fsdp_sft_trainer \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.multiturn.enable=true \
  data.multiturn.messages_key=messages \
  data.micro_batch_size_per_gpu=1 \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.max_length="${MAX_LENGTH}" \
  data.truncation=error \
  model.partial_pretrain="${MODEL_PATH}" \
  model.trust_remote_code=true \
  model.enable_gradient_checkpointing=true \
  model.fsdp_config.model_dtype=bf16 \
  use_remove_padding=true \
  ulysses_sequence_parallel_size="${ULYSSES_SEQUENCE_PARALLEL_SIZE}" \
  optim.lr="${LEARNING_RATE}" \
  optim.weight_decay=0.01 \
  optim.lr_warmup_steps_ratio=0.05 \
  optim.clip_grad=1.0 \
  optim.lr_scheduler=cosine \
  trainer.default_local_dir="${OUTPUT_DIR}" \
  trainer.project_name=skill-alpha-sft \
  trainer.experiment_name="${RUN_ID}" \
  trainer.logger='[console]' \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq=-1 \
  trainer.seed=42 \
  trainer.n_gpus_per_node="${NPROC}"
INNER_EOF

