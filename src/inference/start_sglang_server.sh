#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

: "${CONTAINER_NAME:?Set CONTAINER_NAME in .env}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES in .env}"
: "${MODEL_PATH:?Set MODEL_PATH to a merged HuggingFace checkpoint}"
: "${SERVED_MODEL_NAME:?Set SERVED_MODEL_NAME}"
: "${PORT:?Set PORT}"

TP_SIZE="${TP_SIZE:-$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.85}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-}"
LOG_DIR="${LOG_DIR:-/outputs/skill-alpha/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/sglang_${SERVED_MODEL_NAME}.log}"
HOST="${HOST:-0.0.0.0}"
WAIT_TIMEOUT="${WAIT_TIMEOUT:-600}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${MODEL_PATH}/chat_template.jinja}"

docker exec -i \
  -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
  "${CONTAINER_NAME}" bash -s -- \
  "${MODEL_PATH}" "${SERVED_MODEL_NAME}" "${HOST}" "${PORT}" "${TP_SIZE}" \
  "${MEM_FRACTION_STATIC}" "${MAX_RUNNING_REQUESTS}" "${LOG_DIR}" \
  "${LOG_FILE}" "${CHAT_TEMPLATE}" <<'INNER_EOF'
set -euo pipefail

MODEL_PATH="$1"
SERVED_MODEL_NAME="$2"
HOST="$3"
PORT="$4"
TP_SIZE="$5"
MEM_FRACTION_STATIC="$6"
MAX_RUNNING_REQUESTS="$7"
LOG_DIR="$8"
LOG_FILE="$9"
CHAT_TEMPLATE="${10}"

[[ -d "${MODEL_PATH}" ]] || { echo "MODEL_PATH not found: ${MODEL_PATH}" >&2; exit 2; }
mkdir -p "${LOG_DIR}"

ARGS=(
  --model-path "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --host "${HOST}"
  --port "${PORT}"
  --tp-size "${TP_SIZE}"
  --mem-fraction-static "${MEM_FRACTION_STATIC}"
  --trust-remote-code
)
[[ -f "${CHAT_TEMPLATE}" ]] && ARGS+=(--chat-template "${CHAT_TEMPLATE}")
[[ -n "${MAX_RUNNING_REQUESTS}" ]] && ARGS+=(--max-running-requests "${MAX_RUNNING_REQUESTS}")

if ss -ltn | awk '{print $4}' | grep -qE "[:.]${PORT}$"; then
  echo "Port ${PORT} is already listening; refusing to replace the existing service." >&2
  exit 2
fi

nohup python3 -m sglang.launch_server "${ARGS[@]}" >"${LOG_FILE}" 2>&1 &
echo "$!" >"${LOG_FILE}.pid"
echo "Submitted SGLang server: pid=$(cat "${LOG_FILE}.pid") log=${LOG_FILE}"
INNER_EOF

deadline=$((SECONDS + WAIT_TIMEOUT))
while (( SECONDS < deadline )); do
  if curl -fsS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    echo "SGLang server is ready on port ${PORT}; model=${SERVED_MODEL_NAME}"
    exit 0
  fi
  sleep 5
done

echo "SGLang did not become ready. Inspect ${LOG_FILE}" >&2
exit 1
