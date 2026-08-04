from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skill_alpha_env.benchmarks.base import (
    CheckpointRef,
    EvalResult,
    Observation,
    RollbackResult,
    StepResult,
    TransitionCase,
    TransitionOutcome,
)
from skill_alpha_env.worker.client import WorkerClient
from skill_alpha_rl.judge_prompts import (
    CL_BENCH_JUDGE_INSTRUCTION,
    CL_BENCH_JUDGE_SYSTEM_PROMPT,
)


TRAIN_CATEGORIES = {
    "Rule System Application": 0.8,
    "Procedural Task Execution": 0.8,
}
OOD_CATEGORIES = {
    "Domain Knowledge Reasoning",
    "Empirical Discovery & Simulation",
}


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start : end + 1])
        raise


def _messages_to_text(messages: list[dict[str, str]], max_chars: int = 20000) -> str:
    text = "\n\n".join(f"{msg.get('role', 'unknown')}:\n{msg.get('content', '')}" for msg in messages)
    if len(text) > max_chars:
        return text[:max_chars] + "\n\n[TRUNCATED]"
    return text


@dataclass(frozen=True)
class CLBenchTask:
    messages: list[dict[str, str]]
    rubrics: list[str]
    metadata: dict[str, Any]

    @property
    def task_id(self) -> str:
        return self.metadata["task_id"]

    @property
    def context_id(self) -> str:
        return self.metadata["context_id"]

    @property
    def category(self) -> str:
        return self.metadata["context_category"]


class CLBenchDataset:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._tasks: list[CLBenchTask] | None = None
        self._by_task_id: dict[str, CLBenchTask] | None = None

    @property
    def tasks(self) -> list[CLBenchTask]:
        if self._tasks is None:
            self._tasks = []
            with self.path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    self._tasks.append(
                        CLBenchTask(
                            messages=row["messages"],
                            rubrics=row["rubrics"],
                            metadata=row["metadata"],
                        )
                    )
        return self._tasks

    @property
    def by_task_id(self) -> dict[str, CLBenchTask]:
        if self._by_task_id is None:
            self._by_task_id = {task.task_id: task for task in self.tasks}
        return self._by_task_id

    def runtime_split(self) -> dict[str, list[CLBenchTask]]:
        """Build deterministic context-level splits at runtime.

        This does not write split files and does not mutate the dataset.
        """
        context_ids_by_category: dict[str, set[str]] = {}
        for task in self.tasks:
            context_ids_by_category.setdefault(task.category, set()).add(task.context_id)

        split_contexts: dict[str, set[str]] = {
            "train_source": set(),
            "in_domain_test": set(),
            "ood_test": set(),
        }
        for category, ratio in TRAIN_CATEGORIES.items():
            context_ids = sorted(context_ids_by_category.get(category, set()))
            train_n = int(len(context_ids) * ratio)
            split_contexts["train_source"].update(context_ids[:train_n])
            split_contexts["in_domain_test"].update(context_ids[train_n:])

        for category in OOD_CATEGORIES:
            split_contexts["ood_test"].update(context_ids_by_category.get(category, set()))

        result = {name: [] for name in split_contexts}
        for task in self.tasks:
            for name, context_ids in split_contexts.items():
                if task.context_id in context_ids:
                    result[name].append(task)
                    break
        return result

    def first_task(self, split: str = "in_domain_test") -> CLBenchTask:
        splits = self.runtime_split()
        if split not in splits:
            raise KeyError(f"unknown split: {split}")
        if not splits[split]:
            raise ValueError(f"empty split: {split}")
        return splits[split][0]


class CLBenchEnv:
    benchmark = "cl_bench"

    def __init__(self, dataset: CLBenchDataset, worker: WorkerClient) -> None:
        self.dataset = dataset
        self.worker = worker
        self.task: CLBenchTask | None = None
        self.answer: str | None = None
        self.messages: list[dict[str, str]] | None = None
        self.step_index = 0
        self._last_step_checkpoint: CheckpointRef | None = None

    def reset(self, task_id: str) -> Observation:
        self.task = self.dataset.by_task_id[task_id]
        self.answer = None
        self.messages = list(self.task.messages)
        self.step_index = 0
        self._last_step_checkpoint = None
        return self.observe()

    def observe(self) -> Observation:
        if self.task is None or self.messages is None:
            raise RuntimeError("environment is not reset")
        return Observation(
            messages=list(self.messages),
            metadata={
                **self.task.metadata,
                "benchmark": self.benchmark,
                "source_kind": "context",
            },
        )

    def checkpoint(self, label: str = "static") -> CheckpointRef:
        if self.task is None or self.messages is None:
            raise RuntimeError("environment is not reset")
        return CheckpointRef(
            benchmark=self.benchmark,
            task_id=self.task.task_id,
            state={
                "label": label,
                "messages": self.messages,
                "answer": self.answer,
                "step_index": self.step_index,
            },
        )

    def rollback(self, checkpoint: CheckpointRef) -> Observation:
        if checkpoint.benchmark != self.benchmark:
            raise ValueError(f"wrong checkpoint benchmark: {checkpoint.benchmark}")
        self.task = self.dataset.by_task_id[checkpoint.task_id]
        self.messages = list(checkpoint.state["messages"])
        self.answer = checkpoint.state.get("answer")
        self.step_index = int(checkpoint.state.get("step_index", self.step_index))
        return self.observe()

    def rollback_last_step(self) -> RollbackResult:
        if self._last_step_checkpoint is None:
            return RollbackResult(
                success=False,
                observation=None,
                message="no previous step checkpoint is available",
                metadata={"benchmark": self.benchmark},
            )
        checkpoint = self._last_step_checkpoint
        try:
            observation = self.rollback(checkpoint)
        except Exception as exc:
            return RollbackResult(
                success=False,
                observation=None,
                message=str(exc),
                metadata={"benchmark": self.benchmark, "task_id": checkpoint.task_id},
            )
        self._last_step_checkpoint = None
        return RollbackResult(
            success=True,
            observation=observation,
            message="rolled back exactly one step",
            metadata={
                "benchmark": self.benchmark,
                "task_id": checkpoint.task_id,
                "restored_step_index": self.step_index,
            },
        )

    def capture_transition_case(
        self,
        label: str = "transition",
        failure_signal: dict[str, Any] | None = None,
    ) -> TransitionCase:
        if self.task is None:
            raise RuntimeError("environment is not reset")
        checkpoint = self.checkpoint(label)
        return TransitionCase(
            case_id=f"{self.benchmark}:{self.task.task_id}:{label}",
            benchmark=self.benchmark,
            task_id=self.task.task_id,
            checkpoint=checkpoint,
            observation=self.observe(),
            task_metadata=self.task.metadata,
            verifier_context={"rubrics": self.task.rubrics},
            failure_signal=failure_signal,
        )

    def rollout_one_step(
        self,
        case: TransitionCase,
        *,
        skill_text: str = "",
        skill_label: str = "candidate",
        max_tokens: int = 512,
        temperature: float = 0.0,
    ) -> TransitionOutcome:
        self.rollback(case.checkpoint)
        observation = self.observe()
        messages = [dict(message) for message in observation.messages]
        if skill_text.strip():
            instruction = f"Use this skill guidance when answering:\n\n{skill_text}"
            for message in messages:
                if message.get("role") == "system":
                    message["content"] = message.get("content", "") + "\n\n" + instruction
                    break
            else:
                messages.insert(0, {"role": "system", "content": instruction})
        result = self.worker.chat(messages, max_tokens=max_tokens, temperature=temperature)
        self.answer = result.content
        self.step_index += 1
        return TransitionOutcome(
            case_id=case.case_id,
            skill_label=skill_label,
            output=result.content,
            observation=result.content,
            env_metrics={
                "execution_success": True,
                "rubric_scores": {},
            },
            metadata={
                "model": result.model,
                "latency_sec": result.latency_sec,
                "benchmark": self.benchmark,
            },
        )

    def step(self, *, max_tokens: int = 512, temperature: float = 0.0) -> StepResult:
        pre_step_checkpoint = self.checkpoint(f"pre_step_{self.step_index}")
        self._last_step_checkpoint = pre_step_checkpoint
        observation = self.observe()
        result = self.worker.chat(
            observation.messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        self.answer = result.content
        self.step_index += 1
        return StepResult(
            observation=observation,
            output=result.content,
            done=True,
            metadata={
                "model": result.model,
                "latency_sec": result.latency_sec,
                "step_index": self.step_index,
                "step_success": True,
                "pre_step_checkpoint_label": pre_step_checkpoint.state["label"],
            },
        )

    def evaluate(self) -> EvalResult:
        if self.task is None:
            raise RuntimeError("environment is not reset")
        if not self.answer:
            return EvalResult(
                passed=False,
                score=0.0,
                metrics={"num_rubrics": len(self.task.rubrics), "rubric_results": []},
                verifier_message="No answer was produced.",
            )

        if not isinstance(self.worker, WorkerClient):
            return EvalResult(
                passed=False,
                score=0.0,
                metrics={"num_rubrics": len(self.task.rubrics), "rubric_results": []},
                verifier_message="CL-Bench rubric judge requires WorkerClient.",
            )

        judge_model = os.environ.get("CL_BENCH_JUDGE_MODEL") or os.environ.get("STEP_VERIFIER_MODEL") or self.worker.settings.transition_verifier_model
        payload = {
            "task_metadata": self.task.metadata,
            "conversation": _messages_to_text(self.task.messages),
            "answer": self.answer,
            "rubrics": self.task.rubrics,
            "output_schema": {
                "rubric_results": [
                    {
                        "index": "0-based rubric index",
                        "passed": "boolean",
                        "evidence": "short quote-free explanation",
                    }
                ],
                "summary": "short explanation",
            },
            "instruction": CL_BENCH_JUDGE_INSTRUCTION,
        }
        result = self.worker.chat(
            [
                {"role": "system", "content": CL_BENCH_JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            max_tokens=1800,
            temperature=0.0,
            model=judge_model,
        )
        judged = _extract_json(result.content)
        rubric_results = judged.get("rubric_results", [])
        normalized: list[dict[str, Any]] = []
        if isinstance(rubric_results, list):
            for idx, item in enumerate(rubric_results[: len(self.task.rubrics)]):
                if not isinstance(item, dict):
                    item = {}
                normalized.append(
                    {
                        "index": int(item.get("index", idx)),
                        "passed": bool(item.get("passed", False)),
                        "evidence": str(item.get("evidence", "")),
                    }
                )
        while len(normalized) < len(self.task.rubrics):
            normalized.append(
                {
                    "index": len(normalized),
                    "passed": False,
                    "evidence": "Judge did not return a result for this rubric.",
                }
            )
        passed_count = sum(1 for item in normalized if item["passed"])
        score = passed_count / len(self.task.rubrics) if self.task.rubrics else 1.0
        passed = passed_count == len(self.task.rubrics)
        return EvalResult(
            passed=passed,
            score=score,
            metrics={
                "num_rubrics": len(self.task.rubrics),
                "passed_rubrics": passed_count,
                "rubric_results": normalized,
                "answer_chars": len(self.answer or ""),
                "judge_model": result.model or judge_model,
                "judge_latency_sec": result.latency_sec,
            },
            verifier_message=str(judged.get("summary", "")),
        )
