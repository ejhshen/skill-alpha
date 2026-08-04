#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
INFERENCE_DIR = SRC_DIR / "inference"

for root in (PROJECT_DIR, SRC_DIR, INFERENCE_DIR):
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

from skill_alpha_env.config import get_settings
from skill_alpha_env.worker.client import WorkerClient
from skill_alpha_rl.evidence import EvidenceSerializationConfig, estimate_tokens, serialize_evidence_batch
from inference.skill_alpha_inference import infer_one


DATA_ROOT = Path(os.environ.get("SKILL_ALPHA_DATA_ROOT", "/datasets/skill-alpha"))
CL_DATA_DIR = Path(os.environ.get("SKILL_ALPHA_CL_DATA_DIR", str(DATA_ROOT / "prepared" / "cl_bench")))
DEFAULT_OUTPUT_ROOT = Path(os.environ.get("SKILL_ALPHA_OUTPUT_ROOT", "/outputs/skill-alpha/evals"))
SOURCE_TRACE_PATHS = {
    "spreadsheetbench": Path(
        os.environ.get(
            "SPREADSHEET_SOURCE_TRACES",
            str(DATA_ROOT / "source_traces" / "spreadsheetbench_train.jsonl"),
        )
    ),
    "tau2_airline": Path(
        os.environ.get(
            "TAU2_AIRLINE_SOURCE_TRACES",
            str(DATA_ROOT / "source_traces" / "tau2_airline_train.jsonl"),
        )
    ),
    "tau2_retail": Path(
        os.environ.get(
            "TAU2_RETAIL_SOURCE_TRACES",
            str(DATA_ROOT / "source_traces" / "tau2_retail_train.jsonl"),
        )
    ),
    "tau2_telecom": Path(
        os.environ.get(
            "TAU2_TELECOM_SOURCE_TRACES",
            str(DATA_ROOT / "source_traces" / "tau2_telecom_train.jsonl"),
        )
    ),
}


def quality_gate_config(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "max_attempts": args.quality_max_attempts,
        "max_skill_chars": args.max_skill_chars,
        "create_disable_ratio": args.create_disable_ratio,
        "temperature": args.skill_temperature,
    }


def quality_gate_matches(metadata: dict[str, Any], args: argparse.Namespace) -> bool:
    return metadata.get("quality_gate") == quality_gate_config(args)


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("[cmd] " + " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_DIR, env=env or os.environ.copy(), check=True)


def create_skill_client(args: argparse.Namespace) -> WorkerClient:
    base_settings = get_settings(PROJECT_DIR / ".env")
    skill_base_url = (args.skill_base_url or "").rstrip("/")
    skill_api_key = args.skill_api_key or ""
    if not skill_base_url:
        raise ValueError("Skill-Alpha generation requires --skill-base-url or SKILL_ALPHA_OPENAI_BASE_URL")
    if not skill_api_key:
        raise ValueError("Skill-Alpha generation requires --skill-api-key or SKILL_ALPHA_API_KEY")
    return WorkerClient(
        settings=replace(
            base_settings,
            openai_base_url=skill_base_url,
            openai_api_key=skill_api_key,
            skill_update_model=args.skill_model,
        ),
        model=args.skill_model,
        timeout_sec=args.skill_timeout_sec,
    )


def ensure_cl_data() -> None:
    if (CL_DATA_DIR / "test_tasks.jsonl").exists() and (CL_DATA_DIR / "test_contexts.jsonl").exists():
        return
    run_cmd([
        sys.executable,
        "src/evaluation/cl_bench.py",
        "prepare",
        "--output-dir",
        str(CL_DATA_DIR),
    ])


def cl_context_evidence(row: dict[str, Any]) -> str:
    doc_path = row.get("doc_path")
    if doc_path and Path(doc_path).exists():
        doc_text = Path(doc_path).read_text(encoding="utf-8")
    else:
        parts = []
        for msg in row.get("messages") or []:
            parts.append(f"[{msg.get('role', 'unknown')}]\n{msg.get('content', '')}")
        doc_text = "\n\n".join(parts)
    return "\n".join([
        "## CL-Bench Long Context Evidence",
        f"context_id: {row.get('context_id')}",
        f"split: {row.get('split')}",
        f"category: {row.get('category')}",
        "",
        doc_text,
    ]).strip()


def split_cl_evidence(evidence: str, chunk_chars: int) -> list[str]:
    if chunk_chars <= 0 or len(evidence) <= chunk_chars:
        return [evidence]
    chunks: list[str] = []
    current = ""
    for part in evidence.split("\n\n"):
        separator = "\n\n" if current else ""
        if len(current) + len(separator) + len(part) <= chunk_chars:
            current += separator + part
            continue
        if current.strip():
            chunks.append(current.strip())
            current = ""
        while len(part) > chunk_chars:
            chunks.append(part[:chunk_chars].strip())
            part = part[chunk_chars:]
        current = part
    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def truncate_cl_evidence_at_paragraph_boundary(evidence: str, max_chars: int) -> str:
    if max_chars <= 0 or len(evidence) <= max_chars:
        return evidence

    suffix = "\n\n[truncated at paragraph boundary]"
    budget = max(0, max_chars - len(suffix))
    if budget <= 0:
        return suffix.strip()

    paragraphs = [part.strip() for part in evidence.split("\n\n") if part.strip()]
    kept: list[str] = []
    current_len = 0
    for paragraph in paragraphs:
        separator_len = 2 if kept else 0
        if current_len + separator_len + len(paragraph) > budget:
            break
        kept.append(paragraph)
        current_len += separator_len + len(paragraph)

    if not kept:
        lines = [line.rstrip() for line in evidence.splitlines() if line.strip()]
        current_len = 0
        for line in lines:
            separator_len = 1 if kept else 0
            if current_len + separator_len + len(line) > budget:
                break
            kept.append(line)
            current_len += separator_len + len(line)
        body = "\n".join(kept).rstrip()
    else:
        body = "\n\n".join(kept).rstrip()

    if not body:
        body = evidence[:budget].rsplit(" ", 1)[0].rstrip()
    return body + suffix


def format_cl_evidence_chunk(row: dict[str, Any], chunk: str, chunk_idx: int, chunk_count: int) -> str:
    if chunk_count <= 1:
        return chunk
    return "\n".join([
        "## CL-Bench Long Context Evidence Chunk",
        f"context_id: {row.get('context_id')}",
        f"split: {row.get('split')}",
        f"category: {row.get('category')}",
        f"chunk: {chunk_idx}/{chunk_count}",
        "",
        "Use this chunk to update the same SKILL.md. Preserve useful rules from earlier chunks, merge overlapping guidance, and prune unsupported details.",
        "",
        chunk,
    ]).strip()


def generate_cl_skills(args: argparse.Namespace, run_root: Path) -> Path:
    ensure_cl_data()
    model_dir_name = safe_name(args.skill_model)
    skill_dir = run_root / "cl_bench" / "skills" / model_dir_name
    meta_path = skill_dir / "_metadata.jsonl"
    contexts = read_jsonl(CL_DATA_DIR / "test_contexts.jsonl")
    if args.max_tasks > 0:
        task_rows = read_jsonl(CL_DATA_DIR / "test_tasks.jsonl")[: args.max_tasks]
        needed_contexts = {str(row.get("context_id")) for row in task_rows if row.get("context_id")}
        contexts = [row for row in contexts if str(row.get("context_id")) in needed_contexts]
    if args.cl_max_contexts > 0:
        contexts = contexts[: args.cl_max_contexts]
    client = create_skill_client(args)
    skill_extra_body = json.loads(args.skill_extra_body) if args.skill_extra_body else None
    done = set()
    if meta_path.exists() and not args.force_skill_gen:
        for row in read_jsonl(meta_path):
            if row.get("ok") and row.get("context_id") and quality_gate_matches(row, args):
                done.add(str(row["context_id"]))
    total = len(contexts)
    for idx, row in enumerate(contexts, 1):
        context_id = str(row["context_id"])
        out_dir = skill_dir / context_id
        skill_path = out_dir / "SKILL.md"
        if context_id in done and skill_path.exists() and not args.force_skill_gen:
            print(f"[skill-alpha][cl_bench] resume_skip {idx}/{total} context_id={context_id}", flush=True)
            continue
        evidence = cl_context_evidence(row)
        segmented_evidence = False
        if args.cl_max_evidence_chars > 0 and len(evidence) > args.cl_max_evidence_chars:
            chunks = split_cl_evidence(evidence, args.cl_max_evidence_chars)
            segmented_evidence = True
            print(
                f"[skill-alpha][cl_bench] generate {idx}/{total} context_id={context_id} "
                f"evidence_chars={len(evidence)} segments={len(chunks)} segment_chars={args.cl_max_evidence_chars}",
                flush=True,
            )
        elif args.cl_edit_steps > 0:
            chunks = [evidence] * args.cl_edit_steps
            print(
                f"[skill-alpha][cl_bench] generate {idx}/{total} context_id={context_id} "
                f"evidence_chars={len(evidence)} edit_steps={len(chunks)} chunking=disabled segmented=false",
                flush=True,
            )
        else:
            chunks = split_cl_evidence(evidence, args.cl_evidence_chunk_chars)
            print(
                f"[skill-alpha][cl_bench] generate {idx}/{total} context_id={context_id} "
                f"evidence_chars={len(evidence)} chunks={len(chunks)} chunk_chars={args.cl_evidence_chunk_chars}",
                flush=True,
            )
        started = time.time()
        try:
            current_skill = ""
            final_result: dict[str, Any] | None = None
            generation_failed_steps = 0
            actions_path = out_dir / "actions.jsonl"
            if actions_path.exists():
                actions_path.unlink()
            for chunk_idx, chunk in enumerate(chunks, start=1):
                if segmented_evidence:
                    chunk_evidence = "\n".join([
                        "## CL-Bench Sequential Context Segment",
                        f"segment: {chunk_idx}/{len(chunks)}",
                        "Use this segment to continue editing the same SKILL.md. Preserve useful rules from earlier segments, add missing reusable guidance, merge overlap, prune unsupported details, or NOOP only when the current skill is already sufficient for this segment.",
                        "",
                        chunk,
                    ]).strip()
                    print(
                        f"[skill-alpha][cl_bench] segment {idx}/{total} context_id={context_id} "
                        f"segment={chunk_idx}/{len(chunks)} chars={len(chunk_evidence)}",
                        flush=True,
                    )
                elif args.cl_edit_steps > 0:
                    chunk_evidence = "\n".join([
                        "## CL-Bench Full Context Evidence",
                        f"edit_step: {chunk_idx}/{len(chunks)}",
                        "Use the same full context to iteratively improve SKILL.md. Preserve correct prior edits, add missing reusable rules, merge overlap, prune unsupported details, or NOOP only when the skill is already sufficient.",
                        "",
                        chunk,
                    ]).strip()
                    print(
                        f"[skill-alpha][cl_bench] edit_step {idx}/{total} context_id={context_id} "
                        f"step={chunk_idx}/{len(chunks)} chars={len(chunk_evidence)}",
                        flush=True,
                    )
                else:
                    chunk_evidence = format_cl_evidence_chunk(row, chunk, chunk_idx, len(chunks))
                    print(
                        f"[skill-alpha][cl_bench] chunk {idx}/{total} context_id={context_id} "
                        f"chunk={chunk_idx}/{len(chunks)} chars={len(chunk_evidence)}",
                        flush=True,
                    )
                result = infer_one(
                    client=client,
                    current_skill=current_skill,
                    evidence_text=chunk_evidence,
                    max_tokens=args.skill_max_tokens,
                    temperature=args.skill_temperature,
                    extra_body=skill_extra_body,
                    quality_max_attempts=args.quality_max_attempts,
                    max_skill_chars=args.max_skill_chars,
                    create_disable_ratio=args.create_disable_ratio,
                )
                current_skill = result["next_skill"]
                final_result = result
                generation_failed_steps += int(bool(result.get("generation_failed")))
                append_jsonl(actions_path, {
                    "context_id": context_id,
                    "edit_step": chunk_idx,
                    "edit_steps": len(chunks),
                    "action": result.get("action"),
                    "action_valid": result.get("action_valid"),
                    "current_skill_chars": result.get("current_skill_chars"),
                    "next_skill_chars": result.get("next_skill_chars"),
                    "latency_sec": result.get("latency_sec"),
                    "quality_status": result.get("quality_status"),
                    "quality_report": result.get("quality_report"),
                    "quality_attempt_count": result.get("quality_attempt_count"),
                    "quality_selected_attempt": result.get("quality_selected_attempt"),
                    "generation_failed": result.get("generation_failed"),
                    "attempts": result.get("attempts"),
                })
            if final_result is None:
                raise RuntimeError(f"no CL evidence/edit steps generated for context_id={context_id}")
            out_dir.mkdir(parents=True, exist_ok=True)
            skill_path.write_text(current_skill.rstrip() + "\n", encoding="utf-8")
            write_json(out_dir / "result.json", {
                **{k: v for k, v in final_result.items() if k != "next_skill"},
                "edit_steps": len(chunks),
                "evidence_chars": len(evidence),
                "cl_evidence_chunk_chars": args.cl_evidence_chunk_chars,
                "cl_edit_steps": args.cl_edit_steps,
            })
            append_jsonl(meta_path, {
                "ok": generation_failed_steps == 0,
                "context_id": context_id,
                "split": row.get("split"),
                "category": row.get("category"),
                "skill_ref": str(skill_path),
                "action": final_result.get("action"),
                "edit_steps": len(chunks),
                "evidence_chars": len(evidence),
                "cl_evidence_chunk_chars": args.cl_evidence_chunk_chars,
                "cl_edit_steps": args.cl_edit_steps,
                "latency_sec": time.time() - started,
                "quality_gate": quality_gate_config(args),
                "generation_failed_steps": generation_failed_steps,
            })
        except Exception as exc:
            append_jsonl(meta_path, {
                "ok": False,
                "context_id": context_id,
                "error": f"{type(exc).__name__}: {exc}",
                "latency_sec": time.time() - started,
            })
            if not args.continue_on_skill_error:
                raise
    return skill_dir


def load_source_traces(group: str, source_limit: int) -> list[dict[str, Any]]:
    path = SOURCE_TRACE_PATHS[group]
    rows = read_jsonl(path)
    if not rows:
        raise FileNotFoundError(f"no source traces found for {group}: {path}")
    ok_rows = [row for row in rows if (row.get("final") or {}).get("ok")]
    ordered = ok_rows + [row for row in rows if row not in ok_rows]
    if source_limit > 0:
        ordered = ordered[:source_limit]
    return ordered


def generate_experience_skills(args: argparse.Namespace, run_root: Path) -> Path:
    model_dir_name = safe_name(args.skill_model)
    exp_root = run_root / "experience"
    client = create_skill_client(args)
    skill_extra_body = json.loads(args.skill_extra_body) if args.skill_extra_body else None
    groups = [group for group in args.experience_groups.split(",") if group]
    for group in groups:
        traces = load_source_traces(group, args.source_limit)
        skill_dir = exp_root / "skills" / model_dir_name / group
        skill_path = skill_dir / "SKILL.md"
        actions_path = skill_dir / "actions.jsonl"
        metadata_path = skill_dir / "metadata.json"
        if skill_path.exists() and metadata_path.exists() and not args.force_skill_gen:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if quality_gate_matches(metadata, args) and metadata.get("quality_complete"):
                print(f"[skill-alpha][{group}] resume_skip {skill_path}", flush=True)
                continue
        skill_dir.mkdir(parents=True, exist_ok=True)
        current_skill = ""
        generation_failed_steps = 0
        total_batches = (len(traces) + args.evidence_batch_size - 1) // args.evidence_batch_size
        if actions_path.exists():
            actions_path.unlink()
        for batch_idx, start in enumerate(range(0, len(traces), args.evidence_batch_size), 1):
            batch = traces[start : start + args.evidence_batch_size]
            current_skill_tokens = estimate_tokens(current_skill)
            # Keep the local Skill-Alpha model inside its 32K context even as
            # the skill document grows across experience batches.
            evidence_token_budget = max(
                args.min_experience_evidence_tokens,
                min(
                    args.experience_evidence_tokens,
                    args.skill_context_tokens
                    - args.skill_max_tokens
                    - current_skill_tokens
                    - args.skill_context_safety_tokens,
                ),
            )
            max_chars_per_trace = max(
                1200,
                int(evidence_token_budget * 3.2 / max(1, len(batch))),
            )
            cfg = EvidenceSerializationConfig(
                max_tokens=evidence_token_budget,
                max_traces=args.evidence_batch_size,
                max_steps_per_trace=args.max_steps_per_trace,
                max_chars_per_trace=max_chars_per_trace,
                legacy_trace_brief_format=True,
            )
            evidence = serialize_evidence_batch(batch, config=cfg)
            print(
                f"[skill-alpha][{group}] batch {batch_idx}/{total_batches} "
                f"traces={len(batch)} evidence_tokens~{evidence.metadata.get('estimated_tokens')} "
                f"budget={evidence_token_budget} current_skill_tokens~{current_skill_tokens} "
                f"max_chars_per_trace={max_chars_per_trace}",
                flush=True,
            )
            completion_tokens = min(
                args.skill_max_tokens,
                max(
                    512,
                    args.skill_context_tokens
                    - estimate_tokens(current_skill)
                    - estimate_tokens(evidence.text)
                    - args.skill_context_safety_tokens,
                ),
            )
            started = time.time()
            result = infer_one(
                client=client,
                current_skill=current_skill,
                evidence_text=evidence.text,
                max_tokens=completion_tokens,
                temperature=args.skill_temperature,
                extra_body=skill_extra_body,
                quality_max_attempts=args.quality_max_attempts,
                max_skill_chars=args.max_skill_chars,
                create_disable_ratio=args.create_disable_ratio,
            )
            current_skill = result["next_skill"]
            generation_failed_steps += int(bool(result.get("generation_failed")))
            append_jsonl(actions_path, {
                "group": group,
                "batch_idx": batch_idx,
                "trace_ids": [row.get("trace_id") or row.get("id") for row in batch],
                "action": result.get("action"),
                "action_valid": result.get("action_valid"),
                "current_skill_chars": result.get("current_skill_chars"),
                "next_skill_chars": result.get("next_skill_chars"),
                "latency_sec": time.time() - started,
                "completion_tokens": completion_tokens,
                "current_skill_tokens_est": current_skill_tokens,
                "evidence_metadata": evidence.metadata,
                "quality_status": result.get("quality_status"),
                "quality_report": result.get("quality_report"),
                "quality_attempt_count": result.get("quality_attempt_count"),
                "quality_selected_attempt": result.get("quality_selected_attempt"),
                "generation_failed": result.get("generation_failed"),
                "attempts": result.get("attempts"),
            })
        skill_path.write_text(current_skill.rstrip() + "\n", encoding="utf-8")
        write_json(metadata_path, {
            "method": "skill_alpha",
            "group": group,
            "skill_generator_model": args.skill_model,
            "source_trace_path": str(SOURCE_TRACE_PATHS[group]),
            "source_trace_count": len(traces),
            "evidence_batch_size": args.evidence_batch_size,
            "experience_evidence_tokens": args.experience_evidence_tokens,
            "min_experience_evidence_tokens": args.min_experience_evidence_tokens,
            "skill_context_tokens": args.skill_context_tokens,
            "skill_context_safety_tokens": args.skill_context_safety_tokens,
            "max_steps_per_trace": args.max_steps_per_trace,
            "skill_temperature": args.skill_temperature,
            "quality_gate": quality_gate_config(args),
            "quality_complete": generation_failed_steps == 0,
            "generation_failed_steps": generation_failed_steps,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        })
        print(f"[skill-alpha][{group}] done skill={skill_path} chars={len(current_skill)}", flush=True)
    return exp_root


def eval_cl(args: argparse.Namespace, run_root: Path, skill_dir: Path) -> None:
    ensure_cl_data()
    out_dir = run_root / "cl_bench"
    for worker_model in args.worker_models.split():
        run_cmd([
            sys.executable,
            "src/evaluation/cl_bench.py",
            "infer-eval",
            "--tasks-jsonl",
            str(CL_DATA_DIR / "test_tasks.jsonl"),
            "--output-dir",
            str(out_dir),
            "--method",
            "skill_alpha",
            "--worker-model",
            worker_model,
            "--skill-dir",
            str(skill_dir),
            "--skill-generator-model",
            args.skill_model,
            "--judge-model",
            args.judge_model,
            "--max-tasks",
            str(args.max_tasks),
            "--workers",
            str(args.eval_workers),
        ])
    run_cmd([
        sys.executable,
        "src/evaluation/cl_bench.py",
        "summarize",
        "--output-dir",
        str(out_dir),
    ])


def eval_experience(args: argparse.Namespace, exp_root: Path) -> None:
    for worker_model in args.worker_models.split():
        run_cmd([
            sys.executable,
            "src/evaluation/experience.py",
            "eval",
            "--groups",
            args.experience_groups,
            "--run-root",
            str(exp_root),
            "--worker-model",
            worker_model,
            "--skill-model",
            safe_name(args.skill_model),
            "--max-tasks",
            str(args.max_tasks),
            "--workers",
            str(args.eval_workers),
            "--spreadsheet-max-turns",
            str(args.spreadsheet_max_turns),
            "--tau2-max-steps",
            str(args.tau2_max_steps),
        ])
    run_cmd([
        sys.executable,
        "src/evaluation/experience.py",
        "summarize",
        "--run-root",
        str(exp_root),
    ])


def command_run(args: argparse.Namespace) -> int:
    run_id = args.run_id or f"skill_alpha_eval_{time.strftime('%Y%m%d_%H%M%S')}"
    run_root = Path(args.output_root) / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    config = {key: value for key, value in vars(args).items() if key != "func"}
    config["skill_api_key_configured"] = bool(config.pop("skill_api_key", ""))
    config["skill_base_url_configured"] = bool(config.pop("skill_base_url", ""))
    config_path = run_root / "run_config.json"
    if config_path.exists():
        prior_config = json.loads(config_path.read_text(encoding="utf-8"))
        prior_quality = {
            "max_attempts": prior_config.get("quality_max_attempts"),
            "max_skill_chars": prior_config.get("max_skill_chars"),
            "create_disable_ratio": prior_config.get("create_disable_ratio"),
            "temperature": prior_config.get("skill_temperature"),
        }
        current_quality = quality_gate_config(args)
        if prior_quality != current_quality:
            raise RuntimeError(
                f"RUN_ID={run_id} uses different or legacy quality-gate settings: "
                f"existing={prior_quality}, requested={current_quality}. "
                "Use a new RUN_ID so regenerated skills are not mixed with existing graded results."
            )
    write_json(config_path, config | {"resolved_run_root": str(run_root)})
    benchmarks = {item.strip() for item in args.benchmarks.split(",") if item.strip()}
    skill_dir: Path | None = None
    exp_root: Path | None = None
    if "cl_bench" in benchmarks:
        skill_dir = generate_cl_skills(args, run_root)
    exp_benchmarks = benchmarks - {"cl_bench"}
    if exp_benchmarks:
        requested_groups = [group for group in args.experience_groups.split(",") if group in exp_benchmarks]
        if not requested_groups:
            requested_groups = [group for group in args.experience_groups.split(",") if group]
        args.experience_groups = ",".join(requested_groups)
        exp_root = generate_experience_skills(args, run_root)
    if not args.generate_only:
        if "cl_bench" in benchmarks and skill_dir is not None:
            eval_cl(args, run_root, skill_dir)
        if exp_root is not None:
            eval_experience(args, exp_root)
    print(json.dumps({"run_root": str(run_root)}, ensure_ascii=False, indent=2), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and evaluate Skill-Alpha skills on CL-Bench, SpreadsheetBench, and tau2-bench.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--run-id", default=os.environ.get("RUN_ID"))
    run.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    run.add_argument("--benchmarks", default=os.environ.get("SKILL_ALPHA_EVAL_BENCHMARKS", "cl_bench,spreadsheetbench,tau2_airline,tau2_retail,tau2_telecom"))
    run.add_argument("--experience-groups", default=os.environ.get("SKILL_ALPHA_EXPERIENCE_GROUPS", "spreadsheetbench,tau2_airline,tau2_retail,tau2_telecom"))
    run.add_argument("--worker-models", default=os.environ.get("WORKER_MODELS", "gpt-4o claude-sonnet-4-5"))
    run.add_argument("--skill-model", default=os.environ.get("SKILL_UPDATE_MODEL", "skill-alpha-sft"))
    run.add_argument("--skill-base-url", default=os.environ.get("SKILL_ALPHA_OPENAI_BASE_URL", os.environ.get("SKILL_ALPHA_BASE_URL", "")))
    run.add_argument("--skill-api-key", default=os.environ.get("SKILL_ALPHA_API_KEY", ""))
    run.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "gpt-5.4"))
    run.add_argument("--max-tasks", type=int, default=int(os.environ.get("SKILL_ALPHA_EVAL_MAX_TASKS", "0")))
    run.add_argument("--eval-workers", type=int, default=int(os.environ.get("SKILL_ALPHA_EVAL_WORKERS", "16")))
    run.add_argument("--generate-only", action="store_true")
    run.add_argument("--force-skill-gen", action="store_true")
    run.add_argument("--continue-on-skill-error", action="store_true")
    run.add_argument("--cl-max-contexts", type=int, default=int(os.environ.get("SKILL_ALPHA_CL_MAX_CONTEXTS", "0")))
    run.add_argument("--cl-max-evidence-chars", type=int, default=int(os.environ.get("SKILL_ALPHA_CL_MAX_EVIDENCE_CHARS", "0")))
    run.add_argument("--cl-evidence-chunk-chars", type=int, default=int(os.environ.get("SKILL_ALPHA_CL_EVIDENCE_CHUNK_CHARS", "24000")))
    run.add_argument("--cl-edit-steps", type=int, default=int(os.environ.get("SKILL_ALPHA_CL_EDIT_STEPS", "0")))
    run.add_argument("--source-limit", type=int, default=int(os.environ.get("SKILL_ALPHA_SOURCE_LIMIT", "0")))
    run.add_argument("--evidence-batch-size", type=int, default=int(os.environ.get("SKILL_ALPHA_EVIDENCE_BATCH_SIZE", "4")))
    run.add_argument("--experience-evidence-tokens", type=int, default=int(os.environ.get("SKILL_ALPHA_EXPERIENCE_EVIDENCE_TOKENS", "16000")))
    run.add_argument("--min-experience-evidence-tokens", type=int, default=int(os.environ.get("SKILL_ALPHA_MIN_EXPERIENCE_EVIDENCE_TOKENS", "4096")))
    run.add_argument("--skill-context-tokens", type=int, default=int(os.environ.get("SKILL_ALPHA_CONTEXT_TOKENS", "32768")))
    run.add_argument("--skill-context-safety-tokens", type=int, default=int(os.environ.get("SKILL_ALPHA_CONTEXT_SAFETY_TOKENS", "8192")))
    run.add_argument("--max-steps-per-trace", type=int, default=int(os.environ.get("SKILL_ALPHA_MAX_STEPS_PER_TRACE", "8")))
    run.add_argument("--skill-max-tokens", type=int, default=int(os.environ.get("SKILL_ALPHA_SKILL_MAX_TOKENS", "2200")))
    run.add_argument("--skill-temperature", type=float, default=float(os.environ.get("SKILL_ALPHA_SKILL_TEMPERATURE", "0.6")))
    run.add_argument("--skill-timeout-sec", type=int, default=int(os.environ.get("SKILL_ALPHA_SKILL_TIMEOUT_SEC", "300")))
    run.add_argument("--skill-extra-body", default=os.environ.get("SKILL_ALPHA_EXTRA_BODY", ""))
    run.add_argument("--quality-max-attempts", type=int, default=int(os.environ.get("SKILL_ALPHA_QUALITY_MAX_ATTEMPTS", "5")))
    run.add_argument("--max-skill-chars", type=int, default=int(os.environ.get("SKILL_ALPHA_MAX_SKILL_CHARS", "48000")))
    run.add_argument("--create-disable-ratio", type=float, default=float(os.environ.get("SKILL_ALPHA_CREATE_DISABLE_RATIO", "0.8")))
    run.add_argument("--spreadsheet-max-turns", type=int, default=int(os.environ.get("SPREADSHEET_MAX_TURNS", "50")))
    run.add_argument("--tau2-max-steps", type=int, default=int(os.environ.get("TAU2_MAX_STEPS", "50")))
    run.set_defaults(func=command_run)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
