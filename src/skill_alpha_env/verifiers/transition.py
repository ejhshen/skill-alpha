from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from skill_alpha_env.benchmarks.base import (
    TransitionCase,
    TransitionComparison,
    TransitionOutcome,
)
from skill_alpha_env.config import Settings, get_settings
from skill_alpha_env.worker.client import WorkerClient
from skill_alpha_rl.judge_prompts import (
    DEFAULT_TRANSITION_RUBRICS,
    SPREADSHEET_TRANSITION_RUBRICS,
    TAU2_COMMON_TRANSITION_RUBRICS,
    TAU2_DOMAIN_TRANSITION_RUBRICS,
    TAU2_FALLBACK_TRANSITION_RUBRICS,
    TRANSITION_DECISION_RULE,
    TRANSITION_JUDGE_SYSTEM_PROMPT,
)


# Retain the public verifier names while keeping the prompt definitions together.
DEFAULT_RUBRICS = DEFAULT_TRANSITION_RUBRICS
BENCHMARK_RUBRICS = {
    "spreadsheetbench": SPREADSHEET_TRANSITION_RUBRICS,
    "tau2_bench": TAU2_FALLBACK_TRANSITION_RUBRICS,
}
TAU2_COMMON_RUBRICS = TAU2_COMMON_TRANSITION_RUBRICS
TAU2_DOMAIN_RUBRICS = TAU2_DOMAIN_TRANSITION_RUBRICS

HARD_FAIL_KEYS = (
    "hard_fail",
    "security_error",
    "timeout",
    "invalid_tool",
    "invalid_action",
    "damaged_state",
)


def _stable_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _clamp01(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _has_hard_fail(metrics: dict[str, Any]) -> bool:
    for key in HARD_FAIL_KEYS:
        if metrics.get(key):
            return True
    if metrics.get("execution_success") is False and metrics.get("error_type"):
        return True
    return False


def _env_rubric_scores(metrics: dict[str, Any]) -> dict[str, float]:
    raw = metrics.get("rubric_scores")
    if isinstance(raw, dict):
        return {str(key): _clamp01(value) for key, value in raw.items()}

    scores: dict[str, float] = {}
    if "execution_success" in metrics:
        scores["action_validity"] = 1.0 if metrics.get("execution_success") else 0.0
    if "local_progress" in metrics:
        scores["local_progress"] = _clamp01(metrics.get("local_progress"))
    if "target_score" in metrics:
        scores["target_range_progress"] = _clamp01(metrics.get("target_score"))
    if "workbook_valid" in metrics:
        scores["workbook_integrity"] = 1.0 if metrics.get("workbook_valid") else 0.0
    if "policy_compliance" in metrics:
        scores["policy_compliance"] = _clamp01(metrics.get("policy_compliance"))
    if "state_progress" in metrics:
        scores["state_progress"] = _clamp01(metrics.get("state_progress"))
    if "side_effect_safety" in metrics:
        scores["side_effect_safety"] = _clamp01(metrics.get("side_effect_safety"))
    return scores


def score_transition(outcome: TransitionOutcome) -> dict[str, Any]:
    """Compute objective environment-side transition scores.

    This intentionally only consumes deterministic env metrics already attached
    to the outcome. Semantic judgement is handled by compare_transitions().
    """
    rubric_scores = _env_rubric_scores(outcome.env_metrics)
    hard_fail = _has_hard_fail(outcome.env_metrics)
    if hard_fail:
        score = 0.0
    elif rubric_scores:
        score = _mean(list(rubric_scores.values()))
    else:
        score = 0.0
    return {
        "score": score,
        "hard_fail": hard_fail,
        "rubric_scores": rubric_scores,
        "metrics_hash": _stable_hash(outcome.env_metrics),
    }


def _rubric_block(benchmark: str, verifier_context: dict[str, Any] | None = None) -> str:
    if benchmark == "cl_bench":
        task_rubrics = (verifier_context or {}).get("rubrics")
        if isinstance(task_rubrics, list) and task_rubrics:
            return "\n".join(f"- cl_bench_rubric_{idx}: {rubric}" for idx, rubric in enumerate(task_rubrics))
        return "Use the CL-Bench task-specific rubrics from verifier_context. If absent, rely only on environment scores."
    if benchmark == "tau2_bench":
        domain = str((verifier_context or {}).get("domain") or "").lower()
        rubrics = {**DEFAULT_RUBRICS, **TAU2_COMMON_RUBRICS, **TAU2_DOMAIN_RUBRICS.get(domain, {})}
        if domain not in TAU2_DOMAIN_RUBRICS:
            rubrics.update(BENCHMARK_RUBRICS.get(benchmark, {}))
        return "\n".join(f"- {name}: {desc}" for name, desc in rubrics.items())
    rubrics = {**DEFAULT_RUBRICS, **BENCHMARK_RUBRICS.get(benchmark, {})}
    return "\n".join(f"- {name}: {desc}" for name, desc in rubrics.items())


def _compact_messages(messages: list[dict[str, str]], max_chars: int = 5000) -> str:
    text = json.dumps(messages, ensure_ascii=False)
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[TRUNCATED]"


def _build_judge_messages(
    case: TransitionCase,
    old: TransitionOutcome,
    new: TransitionOutcome,
    env_old: dict[str, Any],
    env_new: dict[str, Any],
) -> list[dict[str, str]]:
    payload = {
        "benchmark": case.benchmark,
        "task_id": case.task_id,
        "task_metadata": case.task_metadata,
        "failure_signal": case.failure_signal,
        "state_before": {
            "observation_metadata": case.observation.metadata,
            "messages": _compact_messages(case.observation.messages),
            "verifier_context": case.verifier_context,
        },
        "rubrics": _rubric_block(case.benchmark, case.verifier_context),
        "old_transition": {
            "skill_label": old.skill_label,
            "output": old.output[:5000],
            "observation": old.observation[:3000],
            "env_score": env_old,
            "metadata": old.metadata,
        },
        "new_transition": {
            "skill_label": new.skill_label,
            "output": new.output[:5000],
            "observation": new.observation[:3000],
            "env_score": env_new,
            "metadata": new.metadata,
        },
        "output_schema": {
            "old_rubric_scores": {"every listed rubric_name": "number in [0,1]"},
            "new_rubric_scores": {"every listed rubric_name": "number in [0,1]"},
            "preference": "new_better | tie_or_unclear | old_better",
            "reason": "short evidence-based explanation",
        },
        "decision_rule": TRANSITION_DECISION_RULE,
    }
    return [
        {"role": "system", "content": TRANSITION_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if not text:
        raise ValueError("transition judge returned empty content")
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


def _judge_score(judge: dict[str, Any], prefix: str) -> tuple[dict[str, float], float]:
    scores = judge.get(prefix, {})
    if not isinstance(scores, dict):
        scores = {}
    normalized = {str(key): _clamp01(value) for key, value in scores.items()}
    return normalized, _mean(list(normalized.values()))


def compare_transitions(
    case: TransitionCase,
    old: TransitionOutcome,
    new: TransitionOutcome,
    *,
    verifier_client: WorkerClient | None = None,
    settings: Settings | None = None,
    score_margin: float = 0.05,
    env_decision_margin: float = 0.25,
    allow_env_fast_path: bool = True,
) -> TransitionComparison:
    """Compare old/new one-step outcomes and return a binary rollback reward."""
    settings = settings or get_settings()
    env_old = score_transition(old)
    env_new = score_transition(new)
    gates = {
        "case_id": case.case_id,
        "old_hard_fail": env_old["hard_fail"],
        "new_hard_fail": env_new["hard_fail"],
        "llm_judge_called": False,
        "verifier_model": settings.transition_verifier_model,
        "decision_cache_key": _stable_hash(
            {
                "case": case.case_id,
                "old": old.output,
                "new": new.output,
                "env_old": env_old,
                "env_new": env_new,
                "verifier_model": settings.transition_verifier_model,
                "rubric_version": "transition_compare",
            }
        ),
    }

    if env_new["hard_fail"]:
        return TransitionComparison(
            binary_reward=0,
            preference="old_better" if not env_old["hard_fail"] else "tie_or_unclear",
            decision_source="hard_fail_gate",
            old_score=env_old["score"],
            new_score=env_new["score"],
            env_old=env_old,
            env_new=env_new,
            gates=gates,
            reason="new transition has an environment hard failure",
        )

    if env_old["hard_fail"] and not env_new["hard_fail"]:
        return TransitionComparison(
            binary_reward=1,
            preference="new_better",
            decision_source="env_hard_fail_fix",
            old_score=env_old["score"],
            new_score=max(env_new["score"], 1.0),
            env_old=env_old,
            env_new=env_new,
            gates=gates,
            reason="new transition avoids the old environment hard failure",
        )

    if allow_env_fast_path and env_old["rubric_scores"] and env_new["rubric_scores"]:
        diff = env_new["score"] - env_old["score"]
        if abs(diff) >= env_decision_margin:
            preference = "new_better" if diff > 0 else "old_better"
            return TransitionComparison(
                binary_reward=1 if diff > 0 else 0,
                preference=preference,
                decision_source="env_rubric_fast_path",
                old_score=env_old["score"],
                new_score=env_new["score"],
                rubric_scores={
                    "old": env_old["rubric_scores"],
                    "new": env_new["rubric_scores"],
                },
                env_old=env_old,
                env_new=env_new,
                gates=gates,
                reason=f"environment rubric score difference {diff:.3f} exceeds fast-path margin",
            )

    verifier_client = verifier_client or WorkerClient(
        settings=settings,
        model=settings.transition_verifier_model,
        timeout_sec=120,
    )
    messages = _build_judge_messages(case, old, new, env_old, env_new)
    try:
        result = verifier_client.chat(
            messages,
        max_tokens=4096,
            temperature=0.0,
            model=settings.transition_verifier_model,
            extra_body={"response_format": {"type": "json_object"}},
        )
    except RuntimeError:
        result = verifier_client.chat(
            messages,
            max_tokens=4096,
            temperature=0.0,
            model=settings.transition_verifier_model,
        )
    gates["llm_judge_called"] = True
    judge = _extract_json(result.content)
    old_scores, old_score = _judge_score(judge, "old_rubric_scores")
    new_scores, new_score = _judge_score(judge, "new_rubric_scores")
    preference = str(judge.get("preference", "tie_or_unclear"))
    new_better = preference == "new_better" and (new_score - old_score) > score_margin
    return TransitionComparison(
        binary_reward=1 if new_better else 0,
        preference=preference if preference in {"new_better", "tie_or_unclear", "old_better"} else "tie_or_unclear",
        decision_source="llm_judge",
        old_score=old_score,
        new_score=new_score,
        rubric_scores={"old": old_scores, "new": new_scores},
        env_old=env_old,
        env_new=env_new,
        judge=judge,
        gates=gates,
        reason=str(judge.get("reason", "")),
    )
