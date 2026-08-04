# Evaluation

## External inputs

Configure these paths in `.env`:

- `CL_BENCH_PATH`: CL-Bench JSONL;
- `SPREADSHEET_ROOT`: official SpreadsheetBench repository;
- `SPREADSHEET_BENCH_TAR`: verified workbook task archive;
- `TAU2_REPO_ROOT`, `TAU2_SRC`, and `TAU2_DOMAINS_DIR`: tau2-bench source and data;
- source trace JSONL paths used as experience evidence.

## Generate skills

Start a merged Skill-Alpha checkpoint:

```bash
bash src/inference/start_sglang_server.sh
```

Set `SKILL_ALPHA_OPENAI_BASE_URL` to the server's OpenAI-compatible `/v1`
endpoint. If the local SGLang server does not require authentication, use any
non-empty local placeholder for `SKILL_ALPHA_API_KEY`; the client requires the
field to be present.

Generate skills without remote worker evaluation:

```bash
bash src/inference/run_skill_alpha_eval.sh \
  --run-id <run-id> \
  --generate-only
```

The generator uses the current prompt, non-zero temperature, a maximum of five
quality-gated attempts, and the current 48,000-character skill policy.

## Full evaluation

Set `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `WORKER_MODELS`, and `JUDGE_MODEL`, then
run:

```bash
bash src/inference/run_skill_alpha_eval.sh \
  --run-id <run-id> \
  --benchmarks cl_bench,spreadsheetbench,tau2_airline,tau2_retail,tau2_telecom
```

Evaluation behavior:

- CL-Bench appends the generated skill to the original system context and uses
  each task's official rubric.
- SpreadsheetBench completes the task through the official ReAct/bash
  interface and scores the resulting workbook with the official comparator.
- tau2-bench runs the official user-agent simulation and official evaluator.

Independent tasks are evaluated concurrently. `SKILL_ALPHA_EVAL_WORKERS`
controls concurrency, and rate-limit responses are retried by the shared
OpenAI-compatible client. Progress is printed as completed task counts.

## Outputs and resume

All outputs are under `SKILL_ALPHA_OUTPUT_ROOT/<run-id>/`, including skills,
predictions, graded records, raw evaluator artifacts, and summaries. Re-run the
same command with the same run ID to skip completed skill and evaluation
records.
