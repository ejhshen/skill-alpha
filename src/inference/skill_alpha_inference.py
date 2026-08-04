#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from skill_alpha_env.config import get_settings
from skill_alpha_env.worker.client import WorkerClient
from skill_alpha_rl.skill_actions import (
    apply_action,
    format_skill_manager_response,
    parse_skill_manager_output_strict,
    validate_action_schema,
)
from skill_alpha_rl.skill_quality import SkillQualityReport, check_skill_edit_quality
from skill_alpha_rl.prompts import SKILL_ALPHA_SYSTEM_PROMPT, build_skill_alpha_user_prompt


def create_inference_client(args: argparse.Namespace) -> WorkerClient:
    settings = get_settings()
    base_url = (
        args.base_url
        or os.environ.get("SKILL_ALPHA_OPENAI_BASE_URL")
        or settings.openai_base_url
    )
    api_key = (
        args.api_key
        or os.environ.get("SKILL_ALPHA_API_KEY")
        or settings.openai_api_key
    )
    model = args.model or settings.skill_update_model
    if not base_url:
        raise ValueError(
            "Set --base-url, SKILL_ALPHA_OPENAI_BASE_URL, or OPENAI_BASE_URL"
        )
    if not api_key:
        raise ValueError("Set --api-key, SKILL_ALPHA_API_KEY, or OPENAI_API_KEY")
    if not model:
        raise ValueError("Set --model or SKILL_UPDATE_MODEL")
    return WorkerClient(
        settings=replace(
            settings,
            openai_base_url=base_url.rstrip("/"),
            openai_api_key=api_key,
            skill_update_model=model,
        ),
        model=model,
        timeout_sec=args.timeout_sec,
    )


DEFAULT_QUALITY_MAX_ATTEMPTS = 5
DEFAULT_MAX_SKILL_CHARS = 48000
DEFAULT_CREATE_DISABLE_RATIO = 0.8


def read_text_or_empty(path: str | None) -> str:
    if not path:
        return ""
    return Path(path).read_text(encoding="utf-8")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_messages(current_skill: str, evidence_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SKILL_ALPHA_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": build_skill_alpha_user_prompt(
                current_skill=current_skill,
                evidence_text=evidence_text,
            ),
        },
    ]


def quality_retry_messages(
    base_messages: list[dict[str, str]],
    *,
    action: dict[str, Any],
    failures: list[str],
    warnings: list[str],
    allowed_actions: list[str] | None = None,
) -> list[dict[str, str]]:
    issues = [*failures, *warnings]
    feedback = [
        "",
        "<quality_feedback>",
        "The previous proposed edit was rejected by the deterministic skill quality gate.",
        "Problems: " + ", ".join(issues),
        "Rejected action: " + json.dumps(action, ensure_ascii=False),
        "Generate a corrected edit from the same Current SKILL.md and Evidence.",
        (
            "Allowed action types for this retry: " + ", ".join(allowed_actions) + "."
            if allowed_actions
            else "Choose the action type that best satisfies the quality constraints."
        ),
        "Use UPDATE or MERGE instead of CREATE when related guidance already exists.",
        "Do not repeat a section heading inside its content.",
        "Return exactly one non-empty <think> block and one valid <action> block.",
        "</quality_feedback>",
    ]
    messages = [dict(message) for message in base_messages]
    messages[-1]["content"] = messages[-1]["content"].rstrip() + "\n".join(feedback)
    return messages


def parse_failure_report(
    *,
    current_skill: str,
    errors: list[str],
) -> SkillQualityReport:
    return SkillQualityReport(
        hard_failures=list(errors),
        metrics={
            "action_type": "PARSE_ERROR",
            "current_skill_chars": len(current_skill),
            "candidate_skill_chars": len(current_skill),
            "skill_delta_chars": 0,
        },
    )


def quality_attempt_summary(
    *,
    attempt: int,
    raw_response: str,
    think: str,
    action: dict[str, Any],
    parse_errors: list[str],
    action_valid: bool,
    quality_report: SkillQualityReport,
    candidate_skill: str,
    served_model: str,
    latency_sec: float,
    temperature: float,
) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "raw_response": raw_response,
        "think": think,
        "action": action,
        "parse_errors": parse_errors,
        "action_valid": action_valid,
        "quality_report": quality_report.to_dict(),
        "candidate_skill_chars": len(candidate_skill),
        "served_model": served_model,
        "latency_sec": latency_sec,
        "temperature": temperature,
    }


def infer_one(
    *,
    client: WorkerClient,
    current_skill: str,
    evidence_text: str,
    max_tokens: int,
    temperature: float,
    extra_body: dict[str, Any] | None = None,
    quality_max_attempts: int = DEFAULT_QUALITY_MAX_ATTEMPTS,
    max_skill_chars: int = DEFAULT_MAX_SKILL_CHARS,
    create_disable_ratio: float = DEFAULT_CREATE_DISABLE_RATIO,
) -> dict[str, Any]:
    quality_max_attempts = max(1, quality_max_attempts)
    if temperature <= 0:
        raise ValueError("skill generation temperature must be greater than 0")
    if not 0 < create_disable_ratio <= 1:
        raise ValueError("create_disable_ratio must be in (0, 1]")
    create_disable_chars = int(max_skill_chars * create_disable_ratio)
    create_disabled = len(current_skill) >= create_disable_chars
    allowed_actions = ["UPDATE", "MERGE", "PRUNE", "NOOP"] if create_disabled else None
    base_messages = build_messages(current_skill, evidence_text)
    if create_disabled:
        base_messages[-1] = {
            **base_messages[-1],
            "content": (
                base_messages[-1]["content"]
                + "\n\n<runtime_constraint>\n"
                + f"The current skill is near the {max_skill_chars}-character hard limit. "
                + "CREATE is not allowed. Choose exactly one of UPDATE, MERGE, PRUNE, or NOOP, "
                + "and prefer a concise edit that preserves verified reusable guidance.\n"
                + "</runtime_constraint>"
            ),
        }
    started = time.time()
    attempts: list[dict[str, Any]] = []
    best_warning_candidate: dict[str, Any] | None = None
    retry_failures: list[str] = []
    retry_warnings: list[str] = []
    retry_action: dict[str, Any] = {"action": "NOOP"}
    total_model_latency = 0.0

    for attempt in range(1, quality_max_attempts + 1):
        messages = (
            base_messages
            if attempt == 1
            else quality_retry_messages(
                base_messages,
                action=retry_action,
                failures=retry_failures,
                warnings=retry_warnings,
                allowed_actions=allowed_actions,
            )
        )
        result = client.chat(messages, max_tokens=max_tokens, temperature=temperature, extra_body=extra_body)
        total_model_latency += result.latency_sec
        raw_response = result.content.strip()
        think, action, parse_errors = parse_skill_manager_output_strict(raw_response)
        blocking_parse_errors = [error for error in parse_errors if error != "empty_think"]
        valid = not blocking_parse_errors and validate_action_schema(action)
        if valid:
            candidate_skill = apply_action(current_skill, action)
            quality_report = check_skill_edit_quality(
                current_skill=current_skill,
                action=action,
                candidate_skill=candidate_skill,
                max_skill_chars=max_skill_chars,
            )
            if "empty_think" in parse_errors:
                quality_report.warnings.append("empty_think")
            if create_disabled and action.get("action") == "CREATE":
                quality_report.hard_failures.append("create_disallowed_near_limit")
                quality_report.metrics["create_disable_chars"] = create_disable_chars
                quality_report.metrics["allowed_actions"] = allowed_actions
            if action.get("action") == "NOOP" and not current_skill.strip():
                quality_report.warnings.append("noop_on_empty_skill")
        else:
            candidate_skill = current_skill
            quality_report = parse_failure_report(
                current_skill=current_skill,
                errors=parse_errors or ["invalid_action_schema"],
            )
        attempt_record = quality_attempt_summary(
            attempt=attempt,
            raw_response=raw_response,
            think=think,
            action=action,
            parse_errors=parse_errors,
            action_valid=valid,
            quality_report=quality_report,
            candidate_skill=candidate_skill,
            served_model=result.model,
            latency_sec=result.latency_sec,
            temperature=temperature,
        )
        attempts.append(attempt_record)

        if not quality_report.hard_failed and not quality_report.warnings:
            selected = {
                "messages": messages,
                "raw_response": raw_response,
                "think": think,
                "action": action,
                "candidate_skill": candidate_skill,
                "quality_report": quality_report,
                "served_model": result.model,
                "selected_attempt": attempt,
                "quality_status": "accepted",
            }
            break
        if not quality_report.hard_failed and quality_report.warnings == ["empty_think"]:
            selected = {
                "messages": messages,
                "raw_response": raw_response,
                "think": think,
                "action": action,
                "candidate_skill": candidate_skill,
                "quality_report": quality_report,
                "served_model": result.model,
                "selected_attempt": attempt,
                "quality_status": "accepted_action_without_think",
            }
            break

        if not quality_report.hard_failed:
            if (
                best_warning_candidate is None
                or len(quality_report.warnings)
                <= len(best_warning_candidate["quality_report"].warnings)
            ):
                best_warning_candidate = {
                    "messages": messages,
                    "raw_response": raw_response,
                    "think": think,
                    "action": action,
                    "candidate_skill": candidate_skill,
                    "quality_report": quality_report,
                    "served_model": result.model,
                    "selected_attempt": attempt,
                    "quality_status": "accepted_with_warnings",
                }

        retry_failures = quality_report.hard_failures
        retry_warnings = quality_report.warnings
        retry_action = action
    else:
        selected = None

    if selected is None and best_warning_candidate is not None:
        selected = best_warning_candidate

    generation_failed = selected is None
    if generation_failed:
        last_attempt = attempts[-1]
        selected = {
            "messages": base_messages,
            "raw_response": last_attempt["raw_response"],
            "think": last_attempt["think"],
            "action": {"action": "NOOP"},
            "candidate_skill": current_skill,
            "quality_report": SkillQualityReport(
                hard_failures=["quality_attempts_exhausted"],
                metrics={
                    "action_type": "FALLBACK",
                    "current_skill_chars": len(current_skill),
                    "candidate_skill_chars": len(current_skill),
                    "skill_delta_chars": 0,
                },
            ),
            "served_model": last_attempt["served_model"],
            "selected_attempt": None,
            "quality_status": "rejected_keep_current",
        }

    action = selected["action"]
    think = selected["think"]
    response = format_skill_manager_response(think, action)
    next_skill = selected["candidate_skill"]
    messages = selected["messages"]
    return {
        "messages": [*messages, {"role": "assistant", "content": response}],
        "raw_response": selected["raw_response"],
        "response": response,
        "think": think,
        "action": action,
        "action_valid": not generation_failed,
        "current_skill_chars": len(current_skill),
        "evidence_chars": len(evidence_text),
        "next_skill_chars": len(next_skill),
        "next_skill": next_skill,
        "served_model": selected["served_model"],
        "latency_sec": total_model_latency,
        "total_latency_sec": time.time() - started,
        "quality_status": selected["quality_status"],
        "quality_report": selected["quality_report"].to_dict(),
        "quality_attempt_count": len(attempts),
        "quality_selected_attempt": selected["selected_attempt"],
        "quality_max_attempts": quality_max_attempts,
        "max_skill_chars": max_skill_chars,
        "create_disable_ratio": create_disable_ratio,
        "create_disable_chars": create_disable_chars,
        "generation_failed": generation_failed,
        "attempts": attempts,
    }


def command_single(args: argparse.Namespace) -> int:
    current_skill = read_text_or_empty(args.current_skill)
    evidence_text = read_text_or_empty(args.evidence)
    if not evidence_text:
        raise ValueError("--evidence is required and must be non-empty")
    client = create_inference_client(args)
    extra_body = json.loads(args.extra_body) if args.extra_body else None
    result = infer_one(
        client=client,
        current_skill=current_skill,
        evidence_text=evidence_text,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        extra_body=extra_body,
        quality_max_attempts=args.quality_max_attempts,
        max_skill_chars=args.max_skill_chars,
        create_disable_ratio=args.create_disable_ratio,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "result.json", {k: v for k, v in result.items() if k != "next_skill"})
    (out_dir / "response.txt").write_text(result["response"], encoding="utf-8")
    (out_dir / "next_skill.md").write_text(result["next_skill"], encoding="utf-8")
    print(json.dumps({"output_dir": str(out_dir), "action": result["action"], "served_model": result["served_model"]}, ensure_ascii=False, indent=2))
    return 2 if result["generation_failed"] else 0


def command_from_sft(args: argparse.Namespace) -> int:
    rows = []
    with Path(args.sft_jsonl).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"empty sft jsonl: {args.sft_jsonl}")
    row = rows[min(max(args.index, 0), len(rows) - 1)]
    messages = row["messages"]
    # Reuse the exact training prompt input; this is the most direct post-deploy smoke.
    current_skill = ""
    evidence_text = ""
    user_content = messages[1]["content"]
    skill_start = user_content.find("<skill>")
    skill_end = user_content.find("</skill>")
    evidence_start = user_content.find("<evidence>")
    evidence_end = user_content.find("</evidence>")
    if skill_start >= 0 and skill_end > skill_start:
        current_skill = user_content[skill_start + len("<skill>") : skill_end].strip()
        if current_skill == "(empty skill)":
            current_skill = ""
    if evidence_start >= 0 and evidence_end > evidence_start:
        evidence_text = user_content[evidence_start + len("<evidence>") : evidence_end].strip()
    if not evidence_text:
        raise ValueError("could not extract evidence from SFT sample")

    client = create_inference_client(args)
    result = infer_one(
        client=client,
        current_skill=current_skill,
        evidence_text=evidence_text,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        quality_max_attempts=args.quality_max_attempts,
        max_skill_chars=args.max_skill_chars,
        create_disable_ratio=args.create_disable_ratio,
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        out_dir / "result.json",
        {
            "example_id": row.get("example_id"),
            "source_action": row.get("action"),
            "predicted_action": result["action"],
            "served_model": result["served_model"],
            "latency_sec": result["latency_sec"],
            "action_valid": result["action_valid"],
            "messages": result["messages"],
        },
    )
    (out_dir / "response.txt").write_text(result["response"], encoding="utf-8")
    (out_dir / "next_skill.md").write_text(result["next_skill"], encoding="utf-8")
    print(
        json.dumps(
            {
                "output_dir": str(out_dir),
                "example_id": row.get("example_id"),
                "source_action": row.get("action"),
                "predicted_action": result["action"],
                "served_model": result["served_model"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 2 if result["generation_failed"] else 0


def command_batch(args: argparse.Namespace) -> int:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions = out_dir / "predictions.jsonl"
    client = create_inference_client(args)
    done_ids = set()
    if predictions.exists() and not args.force:
        with predictions.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    prior = json.loads(line)
                    if prior.get("ok") and not prior.get("generation_failed"):
                        done_ids.add(prior.get("id"))
    rows = []
    with Path(args.input_jsonl).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    total = len(rows)
    completed = 0
    for idx, row in enumerate(rows, 1):
        row_id = str(row.get("id") or row.get("example_id") or idx)
        if row_id in done_ids:
            completed += 1
            continue
        current_skill = row.get("current_skill", "")
        evidence_text = row.get("evidence") or row.get("evidence_text") or ""
        if not evidence_text:
            append_jsonl(predictions, {"id": row_id, "ok": False, "error": "missing evidence"})
            continue
        try:
            result = infer_one(
                client=client,
                current_skill=current_skill,
                evidence_text=evidence_text,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                quality_max_attempts=args.quality_max_attempts,
                max_skill_chars=args.max_skill_chars,
                create_disable_ratio=args.create_disable_ratio,
            )
            append_jsonl(
                predictions,
                {
                    "id": row_id,
                    "ok": not result["generation_failed"],
                    "action": result["action"],
                    "response": result["response"],
                    "next_skill": result["next_skill"],
                    "served_model": result["served_model"],
                    "latency_sec": result["latency_sec"],
                    "quality_status": result["quality_status"],
                    "quality_report": result["quality_report"],
                    "quality_attempt_count": result["quality_attempt_count"],
                    "quality_selected_attempt": result["quality_selected_attempt"],
                    "generation_failed": result["generation_failed"],
                    "attempts": result["attempts"],
                },
            )
        except Exception as exc:
            append_jsonl(predictions, {"id": row_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        completed += 1
        print(f"[skill-alpha-infer] done={completed}/{total} id={row_id}", flush=True)
    print(json.dumps({"output_dir": str(out_dir), "predictions": str(predictions), "rows": total}, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Skill-Alpha deployed model inference utilities.")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model", default=None, help="OpenAI-compatible model name, e.g. deployed sglang model id.")
        p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint for the Skill-Alpha model.")
        p.add_argument("--api-key", default=None, help="API key for the Skill-Alpha model endpoint.")
        p.add_argument("--max-tokens", type=int, default=2200)
        p.add_argument("--temperature", type=float, default=0.6)
        p.add_argument("--timeout-sec", type=int, default=240)
        p.add_argument("--output-dir", required=True)
        p.add_argument("--quality-max-attempts", type=int, default=DEFAULT_QUALITY_MAX_ATTEMPTS)
        p.add_argument("--max-skill-chars", type=int, default=DEFAULT_MAX_SKILL_CHARS)
        p.add_argument("--create-disable-ratio", type=float, default=DEFAULT_CREATE_DISABLE_RATIO)

    p_single = sub.add_parser("single", help="Infer one skill edit from current skill and evidence files.")
    add_common(p_single)
    p_single.add_argument("--current-skill", default=None)
    p_single.add_argument("--evidence", required=True)
    p_single.add_argument("--extra-body", default=None)
    p_single.set_defaults(func=command_single)

    p_sft = sub.add_parser("from-sft", help="Run a post-deploy smoke using one SFT JSONL record.")
    add_common(p_sft)
    p_sft.add_argument("--sft-jsonl", required=True)
    p_sft.add_argument("--index", type=int, default=0)
    p_sft.set_defaults(func=command_from_sft)

    p_batch = sub.add_parser("batch", help="Batch inference from JSONL rows with current_skill and evidence fields.")
    add_common(p_batch)
    p_batch.add_argument("--input-jsonl", required=True)
    p_batch.add_argument("--force", action="store_true")
    p_batch.set_defaults(func=command_batch)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
