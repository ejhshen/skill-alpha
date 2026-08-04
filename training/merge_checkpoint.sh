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
: "${CKPT_ROOT:?Set CKPT_ROOT to a verl checkpoint root visible inside the container}"

CONTAINER_PROJECT_ROOT="${CONTAINER_PROJECT_ROOT:-/workspace/skill-alpha}"
CKPT_STEP="${CKPT_STEP:-}"
TARGET_ROOT="${TARGET_ROOT:-${CKPT_ROOT}_merged_hf}"
BACKEND="${BACKEND:-fsdp}"

docker exec -i \
  -e PYTHONPATH="${CONTAINER_PROJECT_ROOT}:${CONTAINER_PROJECT_ROOT}/src" \
  "${CONTAINER_NAME}" bash -s -- \
  "${CONTAINER_PROJECT_ROOT}" "${CKPT_ROOT}" "${CKPT_STEP}" "${TARGET_ROOT}" "${BACKEND}" <<'INNER_EOF'
set -euo pipefail

PROJECT_ROOT="$1"
CKPT_ROOT="$2"
CKPT_STEP="$3"
TARGET_ROOT="$4"
BACKEND="$5"

if [[ -z "${CKPT_STEP}" ]]; then
  if [[ ! -f "${CKPT_ROOT}/latest_checkpointed_iteration.txt" ]]; then
    echo "Set CKPT_STEP or provide latest_checkpointed_iteration.txt" >&2
    exit 2
  fi
  CKPT_STEP="$(tr -d '[:space:]' < "${CKPT_ROOT}/latest_checkpointed_iteration.txt")"
fi

STEP_DIR="${CKPT_ROOT}/global_step_${CKPT_STEP}"
ACTOR_DIR="${STEP_DIR}/actor"
[[ -d "${ACTOR_DIR}" ]] || ACTOR_DIR="${STEP_DIR}"
TARGET_DIR="${TARGET_ROOT}/global_step_${CKPT_STEP}"

[[ -d "${ACTOR_DIR}" ]] || { echo "Actor checkpoint not found: ${ACTOR_DIR}" >&2; exit 2; }
if [[ -e "${TARGET_DIR}" ]]; then
  echo "Target already exists; refusing to overwrite: ${TARGET_DIR}" >&2
  exit 2
fi

FSDP_CONFIG="${ACTOR_DIR}/fsdp_config.json"
if [[ ! -f "${FSDP_CONFIG}" ]]; then
  WORLD_SIZE="$(find "${ACTOR_DIR}" -maxdepth 1 -name 'model_world_size_*_rank_0.pt' -printf '%f\n' \
    | sed -E 's/model_world_size_([0-9]+)_rank_0\.pt/\1/' | head -1)"
  [[ -n "${WORLD_SIZE}" ]] || { echo "Cannot infer FSDP world size" >&2; exit 2; }
  printf '{"world_size": %s}\n' "${WORLD_SIZE}" > "${FSDP_CONFIG}"
fi

HF_DIR="${ACTOR_DIR}/huggingface"
if [[ ! -f "${HF_DIR}/config.json" ]]; then
  mkdir -p "${HF_DIR}"
  for name in config.json generation_config.json tokenizer.json tokenizer_config.json \
    special_tokens_map.json added_tokens.json merges.txt vocab.json chat_template.jinja; do
    [[ -f "${ACTOR_DIR}/${name}" ]] && cp -a "${ACTOR_DIR}/${name}" "${HF_DIR}/"
  done
fi

cd "${PROJECT_ROOT}"
python3 -m verl.model_merger merge \
  --backend "${BACKEND}" \
  --local_dir "${ACTOR_DIR}" \
  --target_dir "${TARGET_DIR}"

python3 - "${TARGET_DIR}" <<'PY'
import sys
from pathlib import Path
from transformers import AutoConfig

target = Path(sys.argv[1])
AutoConfig.from_pretrained(target, trust_remote_code=True)
if not any(path.suffix in {".safetensors", ".bin"} for path in target.iterdir()):
    raise SystemExit(f"No HuggingFace weight file found under {target}")
print(f"Verified merged checkpoint: {target}")
PY
INNER_EOF

