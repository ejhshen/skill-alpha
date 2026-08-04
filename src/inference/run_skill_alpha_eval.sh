#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_FILE="${ENV_FILE:-${PROJECT_ROOT}/.env}"
if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

: "${CONTAINER_NAME:?Set CONTAINER_NAME in .env}"
: "${SKILL_ALPHA_OPENAI_BASE_URL:?Set SKILL_ALPHA_OPENAI_BASE_URL in .env}"
: "${SKILL_ALPHA_API_KEY:?Set SKILL_ALPHA_API_KEY in .env}"
: "${SKILL_UPDATE_MODEL:?Set SKILL_UPDATE_MODEL in .env}"

CONTAINER_PROJECT_ROOT="${CONTAINER_PROJECT_ROOT:-/workspace/skill-alpha}"
RUN_ID="${RUN_ID:-skill_alpha_eval_$(date +%Y%m%d_%H%M%S)}"
OUTPUT_ROOT="${SKILL_ALPHA_OUTPUT_ROOT:-/outputs/skill-alpha/evals}"

if [[ "${1:-}" == "run" ]]; then
  shift
fi

docker start "${CONTAINER_NAME}" >/dev/null
docker exec \
  -w "${CONTAINER_PROJECT_ROOT}" \
  -e PYTHONPATH="${CONTAINER_PROJECT_ROOT}:${CONTAINER_PROJECT_ROOT}/src" \
  -e SKILL_ALPHA_ROOT="${CONTAINER_PROJECT_ROOT}" \
  -e SKILL_ALPHA_DATA_ROOT="${SKILL_ALPHA_DATA_ROOT:-/datasets/skill-alpha}" \
  -e SKILL_ALPHA_OUTPUT_ROOT="${OUTPUT_ROOT}" \
  -e SKILL_ALPHA_CL_DATA_DIR="${SKILL_ALPHA_CL_DATA_DIR:-/datasets/skill-alpha/prepared/cl_bench}" \
  -e SKILL_ALPHA_OPENAI_BASE_URL="${SKILL_ALPHA_OPENAI_BASE_URL}" \
  -e SKILL_ALPHA_API_KEY="${SKILL_ALPHA_API_KEY}" \
  -e SKILL_UPDATE_MODEL="${SKILL_UPDATE_MODEL}" \
  -e SKILL_ALPHA_EVIDENCE_BATCH_SIZE="${SKILL_ALPHA_EVIDENCE_BATCH_SIZE:-4}" \
  -e OPENAI_BASE_URL="${OPENAI_BASE_URL:-}" \
  -e OPENAI_API_KEY="${OPENAI_API_KEY:-}" \
  -e WORKER_MODELS="${WORKER_MODELS:-}" \
  -e JUDGE_MODEL="${JUDGE_MODEL:-}" \
  -e CL_BENCH_JUDGE_MODEL="${CL_BENCH_JUDGE_MODEL:-${JUDGE_MODEL:-}}" \
  -e CL_BENCH_FALLBACK_JUDGE_MODELS="${CL_BENCH_FALLBACK_JUDGE_MODELS:-}" \
  -e TAU2_NL_ASSERTION_MODEL="${TAU2_NL_ASSERTION_MODEL:-}" \
  -e TAU2_USER_MODEL="${TAU2_USER_MODEL:-}" \
  -e CL_BENCH_PATH="${CL_BENCH_PATH:-/datasets/cl_bench/CL-bench.jsonl}" \
  -e SPREADSHEET_BENCH_TAR="${SPREADSHEET_BENCH_TAR:-/datasets/spreadsheetbench/data/spreadsheetbench_verified_400.tar.gz}" \
  -e SPREADSHEET_ROOT="${SPREADSHEET_ROOT:-/datasets/spreadsheetbench}" \
  -e TAU2_REPO_ROOT="${TAU2_REPO_ROOT:-/datasets/tau2-bench}" \
  -e TAU2_SRC="${TAU2_SRC:-/datasets/tau2-bench/src}" \
  -e TAU2_DOMAINS_DIR="${TAU2_DOMAINS_DIR:-/datasets/tau2-bench/data/tau2/domains}" \
  -e SPREADSHEET_SOURCE_TRACES="${SPREADSHEET_SOURCE_TRACES:-/datasets/skill-alpha/source_traces/spreadsheetbench_train.jsonl}" \
  -e TAU2_AIRLINE_SOURCE_TRACES="${TAU2_AIRLINE_SOURCE_TRACES:-/datasets/skill-alpha/source_traces/tau2_airline_train.jsonl}" \
  -e TAU2_RETAIL_SOURCE_TRACES="${TAU2_RETAIL_SOURCE_TRACES:-/datasets/skill-alpha/source_traces/tau2_retail_train.jsonl}" \
  -e TAU2_TELECOM_SOURCE_TRACES="${TAU2_TELECOM_SOURCE_TRACES:-/datasets/skill-alpha/source_traces/tau2_telecom_train.jsonl}" \
  -e SKILL_ALPHA_SKILL_TEMPERATURE="${SKILL_ALPHA_SKILL_TEMPERATURE:-0.6}" \
  -e SKILL_ALPHA_QUALITY_MAX_ATTEMPTS="${SKILL_ALPHA_QUALITY_MAX_ATTEMPTS:-5}" \
  -e SKILL_ALPHA_MAX_SKILL_CHARS="${SKILL_ALPHA_MAX_SKILL_CHARS:-48000}" \
  -e SKILL_ALPHA_CREATE_DISABLE_RATIO="${SKILL_ALPHA_CREATE_DISABLE_RATIO:-0.8}" \
  -e OPENAI_MAX_RETRIES="${OPENAI_MAX_RETRIES:-12}" \
  -e OPENAI_MAX_RETRY_SLEEP_SEC="${OPENAI_MAX_RETRY_SLEEP_SEC:-300}" \
  "${CONTAINER_NAME}" \
  python3 src/inference/eval_skill_alpha.py run \
  --run-id "${RUN_ID}" \
  --output-root "${OUTPUT_ROOT}" \
  "$@"
