from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
import uuid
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


DEFAULT_DOMAINS = ("airline", "retail", "telecom")
STATE_FILE_NAMES = (
    "db.json",
    "db.toml",
    "user_db.json",
    "user_db.toml",
)
TAU2_REPO_ROOT = Path(os.environ.get("TAU2_REPO_ROOT", "/datasets/tau2-bench"))
TAU2_SRC_DIR = Path(os.environ.get("TAU2_SRC", str(TAU2_REPO_ROOT / "src")))


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)


def _safe_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _safe_replace_dir(src: Path, dst: Path) -> None:
    src = src.resolve()
    dst = dst.resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"snapshot directory does not exist: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _ensure_tau2_import_path() -> None:
    src = str(TAU2_SRC_DIR)
    if src not in sys.path:
        sys.path.insert(0, src)


def _tau2_messages(transcript: list[dict[str, str]]) -> list[Any]:
    _ensure_tau2_import_path()
    from tau2.data_model.message import AssistantMessage, UserMessage

    messages: list[Any] = []
    for msg in transcript:
        role = msg.get("role")
        content = msg.get("content") or ""
        if role == "user":
            messages.append(UserMessage.text(content))
        elif role == "assistant":
            messages.append(AssistantMessage.text(content))
    return messages


def _extract_json_object(text: str, start: int = 0) -> str | None:
    obj_start = text.find("{", start)
    if obj_start < 0:
        return None
    depth = 0
    in_string = False
    escape = False
    for index, char in enumerate(text[obj_start:], start=obj_start):
        if escape:
            escape = False
            continue
        if char == "\\":
            escape = True
            continue
        if char == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[obj_start : index + 1]
    return None


def _parse_tau2_tool_action(response: str) -> tuple[dict[str, Any] | None, str | None]:
    if "ToolAction:" not in response:
        return None, None
    raw = _extract_json_object(response, response.find("ToolAction:") + len("ToolAction:"))
    if raw is None:
        return None, "missing JSON object after ToolAction:"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"invalid ToolAction JSON: {exc}"
    name = payload.get("name")
    arguments = payload.get("arguments", {})
    requestor = payload.get("requestor", "assistant")
    if not isinstance(name, str) or not name:
        return None, "ToolAction JSON must include non-empty name"
    if not isinstance(arguments, dict):
        return None, "ToolAction arguments must be an object"
    if requestor not in {"assistant", "user"}:
        return None, "ToolAction requestor must be assistant or user"
    return {"name": name, "arguments": arguments, "requestor": requestor}, None


def _load_tau2_environment(domain: str, sandbox_dir: Path) -> Any:
    _ensure_tau2_import_path()
    if domain == "airline":
        from tau2.domains.airline.data_model import FlightDB
        from tau2.domains.airline.environment import get_environment

        return get_environment(db=FlightDB.load(str(sandbox_dir / "db.json")))
    if domain == "retail":
        from tau2.domains.retail.data_model import RetailDB
        from tau2.domains.retail.environment import get_environment

        return get_environment(db=RetailDB.load(str(sandbox_dir / "db.json")))
    if domain == "telecom":
        from tau2.domains.telecom.data_model import TelecomDB
        from tau2.domains.telecom.environment import get_environment
        from tau2.domains.telecom.user_data_model import TelecomUserDB

        return get_environment(
            db=TelecomDB.load(str(sandbox_dir / "db.toml")),
            user_db=TelecomUserDB.load(str(sandbox_dir / "user_db.toml")),
        )
    raise ValueError(f"unsupported tau2 domain: {domain}")


def _dump_tau2_environment(domain: str, env: Any, sandbox_dir: Path) -> None:
    if getattr(env, "tools", None) is not None and getattr(env.tools, "db", None) is not None:
        env.tools.db.dump(str(sandbox_dir / ("db.toml" if domain == "telecom" else "db.json")))
    if domain == "telecom" and getattr(env, "user_tools", None) is not None and getattr(env.user_tools, "db", None) is not None:
        env.user_tools.db.dump(str(sandbox_dir / "user_db.toml"))


def _tau2_tools_description(domain: str, sandbox_dir: Path, max_chars: int = 5000) -> str:
    try:
        env = _load_tau2_environment(domain, sandbox_dir)
        desc = env.get_tools_description("assistant") or ""
    except Exception as exc:
        desc = f"[tool description unavailable: {type(exc).__name__}: {exc}]"
    if len(desc) > max_chars:
        return desc[:max_chars] + "\n[TRUNCATED]"
    return desc


@dataclass(frozen=True)
class Tau2Task:
    domain: str
    row: dict[str, Any]
    split: str | None = None

    @property
    def task_id(self) -> str:
        return str(self.row["id"])

    @property
    def instructions(self) -> dict[str, Any]:
        return self.row.get("user_scenario", {}).get("instructions", {})

    @property
    def evaluation_criteria(self) -> dict[str, Any]:
        return self.row.get("evaluation_criteria", {})


class Tau2BenchDataset:
    def __init__(self, domains_dir: str | Path, domains: tuple[str, ...] = DEFAULT_DOMAINS) -> None:
        self.domains_dir = Path(domains_dir)
        self.domains = domains
        self._tasks_by_domain: dict[str, list[Tau2Task]] = {}
        self._splits_by_domain: dict[str, dict[str, list[str]]] = {}
        self._by_key: dict[str, Tau2Task] | None = None

    def tasks(self, domain: str) -> list[Tau2Task]:
        if domain not in self._tasks_by_domain:
            rows = json.loads((self.domains_dir / domain / "tasks.json").read_text(encoding="utf-8"))
            self._tasks_by_domain[domain] = [Tau2Task(domain=domain, row=row) for row in rows]
        return self._tasks_by_domain[domain]

    def split_ids(self, domain: str, split: str) -> list[str]:
        if domain not in self._splits_by_domain:
            path = self.domains_dir / domain / "split_tasks.json"
            self._splits_by_domain[domain] = json.loads(path.read_text(encoding="utf-8"))
        return [str(task_id) for task_id in self._splits_by_domain[domain][split]]

    def split_tasks(self, domain: str, split: str) -> list[Tau2Task]:
        by_id = {task.task_id: task for task in self.tasks(domain)}
        return [
            Tau2Task(domain=domain, row=by_id[task_id].row, split=split)
            for task_id in self.split_ids(domain, split)
            if task_id in by_id
        ]

    @property
    def by_key(self) -> dict[str, Tau2Task]:
        if self._by_key is None:
            self._by_key = {}
            for domain in self.domains:
                for split in ("train", "test"):
                    for task in self.split_tasks(domain, split):
                        self._by_key[f"{domain}:{split}:{task.task_id}"] = task
        return self._by_key

    def first_task(self, domain: str = "airline", split: str = "train") -> Tau2Task:
        tasks = self.split_tasks(domain, split)
        if not tasks:
            raise ValueError(f"empty tau2 split: {domain}/{split}")
        return tasks[0]

    def policy_text(self, domain: str, max_chars: int = 8000) -> str:
        domain_dir = self.domains_dir / domain
        candidates = {
            "airline": ["policy.md"],
            "retail": ["policy.md"],
            "telecom": ["main_policy.md", "tech_support_workflow.md", "tech_support_manual.md"],
        }.get(domain, ["policy.md"])
        parts: list[str] = []
        for name in candidates:
            path = domain_dir / name
            if path.exists():
                parts.append(f"# {name}\n{path.read_text(encoding='utf-8')}")
        text = "\n\n".join(parts)
        if len(text) > max_chars:
            return text[:max_chars] + "\n\n[TRUNCATED]"
        return text


class Tau2BenchEnv:
    benchmark = "tau2_bench"

    def __init__(
        self,
        dataset: Tau2BenchDataset,
        worker: WorkerClient,
        artifact_root: str | Path = "/outputs/skill-alpha/runtime",
    ) -> None:
        self.dataset = dataset
        self.worker = worker
        self.artifact_root = Path(artifact_root)
        self.task: Tau2Task | None = None
        self.task_key: str | None = None
        self.answer: str | None = None
        self.transcript: list[dict[str, str]] = []
        self.sandbox_dir: Path | None = None
        self.step_index = 0
        self._last_step_checkpoint: CheckpointRef | None = None

    def reset(self, key: str) -> Observation:
        self.task = self.dataset.by_key[key]
        self.task_key = key
        self.answer = None
        self.transcript = []
        self.sandbox_dir = self._prepare_sandbox(self.task)
        self.step_index = 0
        self._last_step_checkpoint = None
        return self.observe()

    def _prepare_sandbox(self, task: Tau2Task) -> Path:
        safe_task_id = _safe_name(task.task_id)
        sandbox_dir = self.artifact_root / "tau2_bench" / task.domain / safe_task_id
        if sandbox_dir.exists():
            shutil.rmtree(sandbox_dir)
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        source_dir = self.dataset.domains_dir / task.domain
        for name in STATE_FILE_NAMES:
            source = source_dir / name
            if source.exists():
                _safe_copy_file(source, sandbox_dir / name)
        state_meta = {
            "task_key": self.task_key,
            "domain": task.domain,
            "task_id": task.task_id,
            "split": task.split,
            "source_domain_dir": str(source_dir),
            "state_files": sorted(path.name for path in sandbox_dir.iterdir() if path.is_file()),
        }
        (sandbox_dir / "state_meta.json").write_text(
            json.dumps(state_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return sandbox_dir

    def observe(self) -> Observation:
        if self.task is None:
            raise RuntimeError("environment is not reset")
        instructions = self.task.instructions
        policy = self.dataset.policy_text(self.task.domain)
        tool_desc = _tau2_tools_description(self.task.domain, self.sandbox_dir) if self.sandbox_dir else ""
        user_prompt = (
            "Run exactly one next step for this tau2-bench customer-service task. "
            "You may either respond to the user in natural language or call one official tool. "
            "Do not invent completed tool results; if a tool is needed, emit a ToolAction JSON and the environment will execute it.\n\n"
            f"Domain: {self.task.domain}\n"
            f"Task id: {self.task.task_id}\n"
            f"Split: {self.task.split}\n\n"
            f"Policy excerpt:\n{policy}\n\n"
            f"Available assistant tools:\n{tool_desc}\n\n"
            f"User reason for call:\n{instructions.get('reason_for_call')}\n\n"
            f"Known user info:\n{instructions.get('known_info')}\n\n"
            f"User behavior instructions:\n{instructions.get('task_instructions')}\n\n"
            "For a user-facing turn, answer normally.\n"
            "For a tool step, output exactly:\n"
            "ToolAction:\n"
            "{\"name\":\"TOOL_NAME\",\"arguments\":{},\"requestor\":\"assistant\"}"
        )
        messages = [
            {
                "role": "system",
                "content": "You are a policy-following customer-service agent.",
            },
            {"role": "user", "content": user_prompt},
        ]
        if self.transcript:
            messages = [
                *self.transcript,
                {
                    "role": "user",
                    "content": (
                        "Continue the same customer-service task with the next useful assistant turn. "
                        "If enough information has been provided, provide the final compliant response."
                    ),
                },
            ]
        return Observation(
            messages=messages,
            metadata={
                "benchmark": self.benchmark,
                "source_kind": "experience",
                "task_id": self.task.task_id,
                "domain": self.task.domain,
                "split": self.task.split,
                "task_key": self.task_key,
                "sandbox_dir": str(self.sandbox_dir) if self.sandbox_dir else None,
                "evaluation_criteria": self.task.evaluation_criteria,
                "raw_task": self.task.row,
            },
        )

    def checkpoint(self, label: str = "static") -> CheckpointRef:
        if self.task is None or self.task_key is None or self.sandbox_dir is None:
            raise RuntimeError("environment is not reset")
        safe_task_id = _safe_name(self.task.task_id)
        safe_label = _safe_name(label)
        snapshot_dir = (
            self.artifact_root
            / "checkpoints"
            / self.benchmark
            / self.task.domain
            / safe_task_id
            / safe_label
        )
        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)
        shutil.copytree(self.sandbox_dir, snapshot_dir)
        return CheckpointRef(
            benchmark=self.benchmark,
            task_id=self.task_key,
            state={
                "label": label,
                "snapshot_dir": str(snapshot_dir),
                "sandbox_dir": str(self.sandbox_dir),
                "answer": self.answer,
                "transcript": list(self.transcript),
                "step_index": self.step_index,
            },
        )

    def rollback(self, checkpoint: CheckpointRef) -> Observation:
        if checkpoint.benchmark != self.benchmark:
            raise ValueError(f"wrong checkpoint benchmark: {checkpoint.benchmark}")
        self.task_key = str(checkpoint.task_id)
        self.task = self.dataset.by_key[self.task_key]
        self.sandbox_dir = Path(checkpoint.state["sandbox_dir"])
        _safe_replace_dir(Path(checkpoint.state["snapshot_dir"]), self.sandbox_dir)
        self.answer = checkpoint.state.get("answer")
        self.transcript = list(checkpoint.state.get("transcript", []))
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
            case_id=f"{self.benchmark}:{self.task_key}:{label}",
            benchmark=self.benchmark,
            task_id=self.task_key or self.task.task_id,
            checkpoint=checkpoint,
            observation=self.observe(),
            task_metadata={
                "domain": self.task.domain,
                "split": self.task.split,
                "task_id": self.task.task_id,
                "instructions": self.task.instructions,
            },
            verifier_context={
                "sandbox_dir": str(self.sandbox_dir) if self.sandbox_dir else None,
                "domain": self.task.domain,
                "split": self.task.split,
                "evaluation_criteria": self.task.evaluation_criteria,
            },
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
        messages = list(observation.messages)
        if skill_text.strip():
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": f"Additional domain skill guidance for this single turn:\n\n{skill_text}",
                },
            )
        result = self.worker.chat(messages, max_tokens=max_tokens, temperature=temperature)
        self.answer = result.content
        action_metadata: dict[str, Any] = {
            "action_mode": "message",
            "action_parse_success": True,
            "action_execution_success": None,
            "invalid_action": False,
        }
        execution_success = bool(result.content.strip())
        policy_compliance = 0.5
        state_progress = 0.5 if execution_success else 0.0
        error_type: str | None = None
        if self.sandbox_dir is not None and self.task is not None:
            tool_action, parse_error = _parse_tau2_tool_action(result.content)
            if parse_error:
                execution_success = False
                policy_compliance = 0.0
                state_progress = 0.0
                error_type = "parse_error"
                action_metadata.update(
                    {
                        "action_mode": "tool",
                        "action_parse_success": False,
                        "action_execution_success": False,
                        "invalid_action": True,
                        "parse_error": parse_error,
                    }
                )
            elif tool_action:
                try:
                    _ensure_tau2_import_path()
                    from tau2.data_model.message import ToolCall

                    env = _load_tau2_environment(self.task.domain, self.sandbox_dir)
                    tool_call = ToolCall(
                        id=f"skill-alpha-transition-{self.step_index}",
                        name=tool_action["name"],
                        arguments=tool_action["arguments"],
                        requestor=tool_action["requestor"],
                    )
                    tool_message = env.get_response(tool_call)
                    _dump_tau2_environment(self.task.domain, env, self.sandbox_dir)
                    execution_success = not bool(tool_message.error)
                    policy_compliance = 0.75 if execution_success else 0.0
                    state_progress = 0.75 if execution_success else 0.0
                    if not execution_success:
                        error_type = "tool_error"
                    action_metadata.update(
                        {
                            "action_mode": "tool",
                            "tool_call": tool_call.model_dump(mode="json"),
                            "tool_response": tool_message.model_dump(mode="json"),
                            "action_execution_success": execution_success,
                            "invalid_action": not execution_success,
                        }
                    )
                except Exception as exc:
                    execution_success = False
                    policy_compliance = 0.0
                    state_progress = 0.0
                    error_type = "tool_exception"
                    action_metadata.update(
                        {
                            "action_mode": "tool",
                            "action_execution_success": False,
                            "invalid_action": True,
                            "exception": f"{type(exc).__name__}: {exc}",
                        }
                    )
        self.transcript = observation.messages + [{"role": "assistant", "content": result.content}]
        self.step_index += 1
        return TransitionOutcome(
            case_id=case.case_id,
            skill_label=skill_label,
            output=result.content,
            observation=result.content,
            env_metrics={
                "execution_success": execution_success,
                "action_parse_success": action_metadata["action_parse_success"],
                "action_execution_success": action_metadata["action_execution_success"],
                "invalid_action": bool(action_metadata["invalid_action"]),
                "policy_compliance": policy_compliance,
                "state_progress": state_progress,
                "side_effect_safety": 1.0 if execution_success else 0.0,
                **({"error_type": error_type} if error_type else {}),
            },
            metadata={
                "model": result.model,
                "latency_sec": result.latency_sec,
                "benchmark": self.benchmark,
                "domain": self.task.domain,
                "action": action_metadata,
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
        self.transcript = observation.messages + [{"role": "assistant", "content": result.content}]
        self.step_index += 1
        return StepResult(
            observation=observation,
            output=result.content,
            done=False,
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
        try:
            _ensure_tau2_import_path()
            from tau2.data_model.simulation import SimulationRun, TerminationReason
            from tau2.data_model.tasks import Task
            from tau2.evaluator.evaluator import EvaluationType, evaluate_simulation

            task = Task.model_validate(self.task.row)
            now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            simulation = SimulationRun(
                id=str(uuid.uuid4()),
                task_id=task.id,
                start_time=now,
                end_time=now,
                duration=0.0,
                termination_reason=TerminationReason.AGENT_STOP,
                messages=_tau2_messages(self.transcript),
            )
            reward_info = evaluate_simulation(
                simulation=simulation,
                task=task,
                evaluation_type=EvaluationType.ALL,
                solo_mode=False,
                domain=self.task.domain,
            )
            score = float(reward_info.reward)
            passed = score >= 1.0
            return EvalResult(
                passed=passed,
                score=score,
                metrics={
                    "reward": reward_info.model_dump(mode="json"),
                    "num_messages": len(self.transcript),
                    "answer_chars": len(self.answer or ""),
                    "official_evaluator": "tau2.evaluate_simulation",
                },
                verifier_message="tau2 official evaluator passed." if passed else "tau2 official evaluator failed.",
            )
        except Exception as exc:
            return EvalResult(
                passed=False,
                score=0.0,
                metrics={
                    "error": str(exc),
                    "num_messages": len(self.transcript),
                    "answer_chars": len(self.answer or ""),
                    "official_evaluator": "tau2.evaluate_simulation",
                },
                verifier_message=f"tau2 evaluator error: {exc}",
            )
