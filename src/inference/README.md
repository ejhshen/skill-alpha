# Inference

`skill_alpha_inference.py` applies one Skill-Alpha edit to a `SKILL.md`
document. `eval_skill_alpha.py` repeatedly applies the model to benchmark
evidence and can then run the official benchmark evaluators.

The current inference policy uses:

- non-zero sampling temperature (`0.6` by default);
- at most five attempts for each edit;
- rejection of malformed actions and invalid skill edits;
- a 48,000-character skill limit;
- no new `CREATE` action after 80% of the length limit.

## One edit

```bash
export PYTHONPATH="$PWD:$PWD/src"
python3 src/inference/skill_alpha_inference.py single \
  --base-url "$SKILL_ALPHA_OPENAI_BASE_URL" \
  --api-key "$SKILL_ALPHA_API_KEY" \
  --model "$SKILL_UPDATE_MODEL" \
  --current-skill current/SKILL.md \
  --evidence evidence.json \
  --output-dir outputs/inference/example
```

`evidence.json` contains the evidence used for the current skill edit.
For an unauthenticated local SGLang server, `SKILL_ALPHA_API_KEY` may be any
non-empty local placeholder.

## Benchmark evaluation

Set dataset and endpoint paths in `.env`, then run:

```bash
bash src/inference/run_skill_alpha_eval.sh \
  --run-id skill_alpha_eval \
  --benchmarks cl_bench,spreadsheetbench,tau2_airline,tau2_retail,tau2_telecom
```

Use `--generate-only` to produce and audit skills without invoking downstream
worker evaluation. Resume uses the same `--run-id`: completed skills and graded
tasks are skipped.
