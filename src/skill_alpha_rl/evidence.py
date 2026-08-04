from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Iterable


CHARS_PER_TOKEN = 4


@dataclass(frozen=True)
class EvidenceSerializationConfig:
    max_tokens: int = 4096
    max_traces: int | None = None
    max_steps_per_trace: int = 8
    include_manifest: bool = True
    max_chars_per_trace: int = 12000
    legacy_trace_brief_format: bool = True


@dataclass(frozen=True)
class SerializedEvidence:
    text: str
    metadata: dict[str, Any]


def estimate_tokens(text: str) -> int:
    """Cheap deterministic estimate used before wiring a model tokenizer."""
    if not text:
        return 0
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def truncate_to_tokens(value: Any, max_tokens: int) -> str:
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value or "")
    if estimate_tokens(text) <= max_tokens:
        return text
    max_chars = max(0, max_tokens * CHARS_PER_TOKEN)
    if max_chars <= 16:
        return text[:max_chars]
    return text[: max_chars - 16].rstrip() + " ...[truncated]"


def _compact_json(value: Any, max_tokens: int) -> str:
    return truncate_to_tokens(value or {}, max_tokens)


def _trace_task_text(trace: dict[str, Any]) -> str:
    task_input = trace.get("input") or {}
    return str(task_input.get("task") or task_input.get("context") or "")


def _step_index(step: dict[str, Any], fallback: int) -> int:
    raw = step.get("i", fallback)
    try:
        return int(raw)
    except Exception:
        return fallback


def _step_has_signal(step: dict[str, Any]) -> bool:
    env = step.get("env") or {}
    if env.get("ok") is False:
        return True
    if env.get("score") not in (None, "", 0, 0.0):
        return True
    feedback = str(env.get("feedback") or "").lower()
    if any(marker in feedback for marker in ("error", "failed", "incorrect", "invalid", "success")):
        return True
    if step.get("action"):
        return True
    return False


def select_evidence_steps(steps: list[dict[str, Any]], max_steps: int) -> list[dict[str, Any]]:
    if max_steps <= 0 or len(steps) <= max_steps:
        return steps

    selected: dict[int, dict[str, Any]] = {}
    for fallback, step in enumerate(steps[:2]):
        selected[_step_index(step, fallback)] = step
    for fallback, step in enumerate(steps[-2:], start=max(0, len(steps) - 2)):
        selected[_step_index(step, fallback)] = step

    for fallback, step in enumerate(steps):
        if len(selected) >= max_steps:
            break
        if _step_has_signal(step):
            selected[_step_index(step, fallback)] = step

    if len(selected) < max_steps:
        stride = max(1, len(steps) // max_steps)
        for fallback in range(0, len(steps), stride):
            if len(selected) >= max_steps:
                break
            step = steps[fallback]
            selected[_step_index(step, fallback)] = step

    return [selected[key] for key in sorted(selected)[:max_steps]]


def serialize_trace_evidence(
    trace: dict[str, Any],
    *,
    trace_rank: int = 1,
    max_tokens: int = 4096,
    max_steps: int = 8,
) -> SerializedEvidence:
    if max_tokens <= 0:
        max_tokens = 4096
    header_budget = max(300, max_tokens // 4)
    final_budget = max(200, max_tokens // 5)
    step_budget = max(120, (max_tokens - header_budget - final_budget) // max(1, max_steps))

    task_input = trace.get("input") or {}
    metadata = task_input.get("metadata") or trace.get("metadata") or {}
    steps = trace.get("steps") or []
    selected_steps = select_evidence_steps(steps, max_steps)

    lines = [
        f"## Evidence Trace {trace_rank}",
        f"trace_id: {trace.get('trace_id') or trace.get('id')}",
        f"benchmark: {trace.get('benchmark')} | split: {trace.get('split')} | task_id: {trace.get('task_id')}",
        f"steps: selected {len(selected_steps)} of {len(steps)}",
        "final_result:",
        _compact_json(trace.get("final") or {}, final_budget),
        "task_or_context:",
        truncate_to_tokens(_trace_task_text(trace), header_budget),
    ]
    if metadata:
        lines.extend(["metadata:", _compact_json(metadata, max(120, header_budget // 4))])

    lines.append("selected_steps:")
    for fallback, step in enumerate(selected_steps):
        env = step.get("env") or {}
        lines.append(f"- step: {_step_index(step, fallback)}")
        if step.get("obs"):
            lines.append(f"  obs: {truncate_to_tokens(step.get('obs'), step_budget)}")
        if step.get("thought"):
            lines.append(f"  thought: {truncate_to_tokens(step.get('thought'), max(80, step_budget // 2))}")
        if step.get("response"):
            lines.append(f"  response: {truncate_to_tokens(step.get('response'), step_budget)}")
        if step.get("action"):
            lines.append(f"  action: {truncate_to_tokens(step.get('action'), max(80, step_budget // 2))}")
        if env:
            lines.append(f"  env_feedback: {_compact_json(env, max(100, step_budget // 2))}")
        pre_ref = step.get("pre_state_ref")
        post_ref = step.get("post_state_ref")
        if pre_ref or post_ref:
            lines.append(f"  state_refs: pre={pre_ref} post={post_ref}")

    text = "\n".join(lines)
    if estimate_tokens(text) > max_tokens:
        text = truncate_to_tokens(text, max_tokens)

    return SerializedEvidence(
        text=text,
        metadata={
            "trace_id": trace.get("trace_id") or trace.get("id"),
            "task_id": trace.get("task_id"),
            "benchmark": trace.get("benchmark"),
            "selected_steps": [_step_index(step, idx) for idx, step in enumerate(selected_steps)],
            "total_steps": len(steps),
            "estimated_tokens": estimate_tokens(text),
            "max_tokens": max_tokens,
        },
    )


def serialize_trace_brief_legacy(trace: dict[str, Any], max_steps: int = 8, max_chars: int = 12000) -> SerializedEvidence:
    """Serialize a trace using the compact trace_brief representation."""
    lines = [
        f"Trace id: {trace.get('trace_id')}",
        f"Benchmark: {trace.get('benchmark')} Split: {trace.get('split')} Task: {trace.get('task_id')}",
        f"Final: {json.dumps(trace.get('final') or {}, ensure_ascii=False)[:1200]}",
        "Task/context:",
        str((trace.get("input") or {}).get("task") or (trace.get("input") or {}).get("context") or "")[:2500],
        "Steps:",
    ]
    for step in (trace.get("steps") or [])[:max_steps]:
        lines.append(f"- step {step.get('i')}")
        if step.get("obs"):
            lines.append(f"  obs: {str(step.get('obs'))[:900]}")
        if step.get("thought"):
            lines.append(f"  thought: {str(step.get('thought'))[:900]}")
        if step.get("response"):
            lines.append(f"  response: {str(step.get('response'))[:1200]}")
        if step.get("action"):
            lines.append(f"  action: {json.dumps(step.get('action'), ensure_ascii=False)[:900]}")
        env = step.get("env") or {}
        if env:
            lines.append(f"  env: {json.dumps(env, ensure_ascii=False)[:700]}")
    text = "\n".join(lines)[:max_chars]
    return SerializedEvidence(
        text=text,
        metadata={
            "trace_id": trace.get("trace_id") or trace.get("id"),
            "task_id": trace.get("task_id"),
            "benchmark": trace.get("benchmark"),
            "format": "legacy_trace_brief",
            "estimated_tokens": estimate_tokens(text),
            "max_chars": max_chars,
        },
    )


def _even_budget(total: int, count: int) -> int:
    return max(256, total // max(1, count))


def serialize_evidence_batch(
    traces: Iterable[dict[str, Any]],
    *,
    config: EvidenceSerializationConfig | None = None,
) -> SerializedEvidence:
    cfg = config or EvidenceSerializationConfig()
    trace_list = list(traces)
    if cfg.max_traces is not None:
        trace_list = trace_list[: cfg.max_traces]

    if not trace_list:
        return SerializedEvidence(text="", metadata={"trace_count": 0, "estimated_tokens": 0})

    if cfg.legacy_trace_brief_format:
        serialized = [
            serialize_trace_brief_legacy(
                trace,
                max_steps=cfg.max_steps_per_trace,
                max_chars=cfg.max_chars_per_trace,
            )
            for trace in trace_list
        ]
        text = "\n\n".join(
            f"## Source trajectory {idx}\n{item.text}" for idx, item in enumerate(serialized, start=1)
        )
        return SerializedEvidence(
            text=text,
            metadata={
                "trace_count": len(trace_list),
                "estimated_tokens": estimate_tokens(text),
                "format": "legacy_trace_brief_batch",
                "max_chars_per_trace": cfg.max_chars_per_trace,
                "trace_metadata": [item.metadata for item in serialized],
            },
        )

    manifest_budget = 256 if cfg.include_manifest else 0
    per_trace_tokens = _even_budget(cfg.max_tokens - manifest_budget, len(trace_list))
    serialized = [
        serialize_trace_evidence(
            trace,
            trace_rank=idx,
            max_tokens=per_trace_tokens,
            max_steps=cfg.max_steps_per_trace,
        )
        for idx, trace in enumerate(trace_list, start=1)
    ]

    parts: list[str] = []
    if cfg.include_manifest:
        parts.append(
            "# Evidence Batch\n"
            f"trace_count: {len(trace_list)}\n"
            f"max_tokens: {cfg.max_tokens}\n"
            "policy: task/context + final outcome + selected trajectory steps + env feedback/state refs when available"
        )
    parts.extend(item.text for item in serialized)
    text = "\n\n".join(part for part in parts if part.strip())
    if estimate_tokens(text) > cfg.max_tokens:
        text = truncate_to_tokens(text, cfg.max_tokens)

    return SerializedEvidence(
        text=text,
        metadata={
            "trace_count": len(trace_list),
            "estimated_tokens": estimate_tokens(text),
            "max_tokens": cfg.max_tokens,
            "per_trace_tokens": per_trace_tokens,
            "trace_metadata": [item.metadata for item in serialized],
        },
    )
