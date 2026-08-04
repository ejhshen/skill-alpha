from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Observation:
    messages: list[dict[str, str]]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    output: str
    done: bool
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvalResult:
    passed: bool | None
    score: float | None
    metrics: dict[str, Any] = field(default_factory=dict)
    verifier_message: str | None = None


@dataclass(frozen=True)
class CheckpointRef:
    benchmark: str
    task_id: str
    state: dict[str, Any]


@dataclass(frozen=True)
class RollbackResult:
    success: bool
    observation: Observation | None
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionCase:
    """A rollbackable one-step verification unit."""

    case_id: str
    benchmark: str
    task_id: str
    checkpoint: CheckpointRef
    observation: Observation
    task_metadata: dict[str, Any] = field(default_factory=dict)
    verifier_context: dict[str, Any] = field(default_factory=dict)
    failure_signal: dict[str, Any] | None = None


@dataclass(frozen=True)
class TransitionOutcome:
    """The result of rolling out one worker step from a TransitionCase."""

    case_id: str
    skill_label: str
    output: str
    observation: str = ""
    env_metrics: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TransitionComparison:
    """Binary rollback reward with rubric evidence."""

    binary_reward: int
    preference: str
    decision_source: str
    old_score: float
    new_score: float
    rubric_scores: dict[str, Any] = field(default_factory=dict)
    env_old: dict[str, Any] = field(default_factory=dict)
    env_new: dict[str, Any] = field(default_factory=dict)
    judge: dict[str, Any] = field(default_factory=dict)
    gates: dict[str, Any] = field(default_factory=dict)
    reason: str = ""
