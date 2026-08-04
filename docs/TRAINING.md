# Training

## Input contract

SFT Parquet files must follow verl's multi-turn format and contain a `messages`
column. Each response should follow the Skill-Alpha protocol:

```text
<think>editing rationale</think>
<action>{"action": "...", ...}</action>
```

RL Parquet files must contain:

- `prompt`: the chat prompt consumed by the actor;
- `data_source`: the source identifier;
- `reward_model`: verl-compatible reward metadata;
- `extra_info`: the Skill-Alpha reward metadata.

For environment reward, `extra_info` includes the current skill, benchmark
group, evaluation task anchor, reward mode, and the benchmark-specific
references required by `skill_alpha_rl.reward_compare`. The training launcher
does not synthesize or modify these fields.

## SFT

Configure `.env`:

```bash
CONTAINER_NAME=skill-alpha
CONTAINER_PROJECT_ROOT=/workspace/skill-alpha
CUDA_VISIBLE_DEVICES=<comma-separated GPU ids>
MODEL_PATH=/models/<base-model>
TRAIN_FILE=/datasets/skill-alpha/sft_train.parquet
VAL_FILE=/datasets/skill-alpha/sft_val.parquet
OUTPUT_DIR=/outputs/skill-alpha/checkpoints/<run-id>
```

Then run:

```bash
RUN_ID=<run-id> bash training/run_sft.sh
```

The defaults use three epochs, global batch size 16, sequence length 65,536,
learning rate `5e-6`, bfloat16 FSDP, gradient checkpointing, and checkpoint
interval 200.

## GRPO

In addition to model, data, output, and GPU configuration, set the remote
worker/judge endpoint and model variables from `.env.example`.

```bash
RUN_ID=<run-id> bash training/run_grpo.sh
```

The GRPO launcher uses:

- GRPO with 8 samples per prompt;
- rollout temperature `1.0`;
- response length `32768` and model length `40960`;
- no actor KL loss and no KL reward;
- SGLang rollout;
- environment reward through `SkillAlphaRewardManager`;
- checkpoint interval 20.

The launcher forwards the `RL_*` configuration variables from `.env` into the
container. Use `RL_TOTAL_TRAINING_STEPS=1` for a one-step smoke test. Reusing
the same output directory allows verl to resume from its checkpoint metadata;
reward cache entries under `SKILL_ALPHA_RL_CACHE_ROOT` are also reused.

### Reward judges

`src/skill_alpha_rl/judge_prompts.py` contains the exact judge instructions and
rubrics used by the RL reward path:

- CL-Bench uses the task-specific rubrics supplied by each benchmark record.
- SpreadsheetBench combines common one-step criteria with spreadsheet target,
  operation, output, workbook-safety, and verification criteria.
- tau2-bench combines common one-step customer-service criteria with separate
  airline, retail, or telecom domain criteria.

The transition judge compares the old-skill and candidate-skill worker outcomes
from the same state. Environment failures and deterministic environment metrics
are treated as hard evidence. The LLM judge resolves comparisons that are not
decided by those signals. Final benchmark evaluation remains separate and uses
the benchmark's full-task evaluator.

## Merge

```bash
CKPT_ROOT=/outputs/skill-alpha/checkpoints/<run-id> \
CKPT_STEP=<step> \
TARGET_ROOT=/outputs/skill-alpha/merged/<run-id> \
bash training/merge_checkpoint.sh
```

The merger refuses to overwrite an existing target.
