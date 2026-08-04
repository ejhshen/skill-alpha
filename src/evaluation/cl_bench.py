#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_DIR / "src"
for root in (PROJECT_DIR, SRC_DIR):
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

from skill_alpha_env.benchmarks.cl_bench import CLBenchDataset, TRAIN_CATEGORIES, OOD_CATEGORIES, _extract_json
from skill_alpha_env.config import get_settings
from skill_alpha_env.worker.client import WorkerClient
from skill_alpha_rl.judge_prompts import (
    CL_BENCH_JUDGE_INSTRUCTION,
    CL_BENCH_JUDGE_SYSTEM_PROMPT,
)


DEFAULT_DATASET = Path(os.environ.get("CL_BENCH_PATH", "/datasets/cl_bench/CL-bench.jsonl"))
DEFAULT_SCRATCH = Path(os.environ.get("SKILL_ALPHA_CL_DATA_DIR", "/outputs/skill-alpha/prepared/cl_bench"))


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
        handle.write(jsonl_dumps(row) + "\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(jsonl_dumps(row) + "\n")


def jsonl_dumps(row: dict[str, Any]) -> str:
    # U+2028/U+2029 are valid JSON string chars, but many line-based tools split on them.
    return (
        json.dumps(row, ensure_ascii=False)
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def common_prefix(values: list[str]) -> str:
    if not values:
        return ""
    prefix = values[0]
    for value in values[1:]:
        limit = min(len(prefix), len(value))
        idx = 0
        while idx < limit and prefix[idx] == value[idx]:
            idx += 1
        prefix = prefix[:idx]
        if not prefix:
            break
    return prefix.rstrip()


def split_last_task_paragraph(text: str) -> str:
    parts = re.split(r"\n\s*\n", text.strip())
    if len(parts) <= 1:
        return text.strip()
    return "\n\n".join(parts[:-1]).strip()


def strip_task_like_tail(text: str) -> str:
    text = text.strip()
    parts = re.split(r"\n\s*\n", text)
    if len(parts) <= 1:
        return text
    tail = parts[-1].strip()
    if "?" in tail or re.match(r"^(Which|What|Who|When|Where|Why|How|Can|Should|Please|Tell me|Give me)\b", tail, re.I):
        return "\n\n".join(parts[:-1]).strip()
    return text


def build_context_messages(tasks: list[dict[str, Any]]) -> list[dict[str, str]]:
    first_messages = tasks[0]["messages"]
    system_messages = [m for m in first_messages if m.get("role") == "system"]
    user_texts = [next((m.get("content", "") for m in row["messages"] if m.get("role") == "user"), "") for row in tasks]
    user_context = common_prefix(user_texts)
    if len(user_context) < 100:
        user_context = split_last_task_paragraph(user_texts[0])
    user_context = strip_task_like_tail(user_context)
    user_context = user_context.rstrip()
    messages = list(system_messages)
    if user_context:
        messages.append({"role": "user", "content": user_context})
    return messages


def render_context_doc(context_id: str, category: str, messages: list[dict[str, str]]) -> str:
    lines = [
        f"# CL-Bench Context {context_id}",
        "",
        f"Category: {category}",
        "",
    ]
    for msg in messages:
        lines.append(f"## {msg.get('role', 'unknown').title()} Message")
        lines.append("")
        lines.append(msg.get("content", "").strip())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def task_to_row(task: Any, split: str, idx: int) -> dict[str, Any]:
    return {
        "idx": idx,
        "task_id": task.task_id,
        "context_id": task.context_id,
        "split": split,
        "category": task.category,
        "messages": task.messages,
        "rubrics": task.rubrics,
        "metadata": task.metadata,
    }


def cmd_prepare(args: argparse.Namespace) -> int:
    dataset = CLBenchDataset(args.input_jsonl)
    splits = dataset.runtime_split()
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()) and not args.force:
        print(f"Using existing prepared data: {out}")
    out.mkdir(parents=True, exist_ok=True)

    split_rows: dict[str, list[dict[str, Any]]] = {}
    idx = 0
    for split_name in ("train_source", "in_domain_test", "ood_test"):
        rows: list[dict[str, Any]] = []
        for task in splits[split_name]:
            rows.append(task_to_row(task, split_name, idx))
            idx += 1
        split_rows[split_name] = rows
        write_jsonl(out / f"{split_name}_tasks.jsonl", rows)

    test_rows = split_rows["in_domain_test"] + split_rows["ood_test"]
    write_jsonl(out / "test_tasks.jsonl", test_rows)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        grouped[row["context_id"]].append(row)

    context_rows: list[dict[str, Any]] = []
    context_doc_dir = out / "context_docs"
    for context_id in sorted(grouped):
        group = grouped[context_id]
        messages = build_context_messages(group)
        category = group[0]["category"]
        split = group[0]["split"]
        doc_path = context_doc_dir / f"{context_id}.md"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text(render_context_doc(context_id, category, messages), encoding="utf-8")
        context_rows.append(
            {
                "context_id": context_id,
                "split": split,
                "category": category,
                "messages": messages,
                "metadata": {
                    "context_id": context_id,
                    "context_category": category,
                    "source": "cl_bench_context_dedup",
                },
                "doc_path": str(doc_path),
                "num_tasks": len(group),
            }
        )
    write_jsonl(out / "test_contexts.jsonl", context_rows)

    if test_rows:
        smoke_context = min(context_rows, key=lambda row: (Path(row["doc_path"]).stat().st_size, row["context_id"]))
        context_tasks = [row for row in test_rows if row["context_id"] == smoke_context["context_id"]]
        smoke_task = min(context_tasks, key=lambda row: (len(json.dumps(row["messages"], ensure_ascii=False)), row["task_id"]))
        write_jsonl(out / "smoke_task.jsonl", [smoke_task])
        write_jsonl(out / "smoke_contexts.jsonl", [smoke_context])

    summary = {
        "dataset": str(args.input_jsonl),
        "train_categories": TRAIN_CATEGORIES,
        "ood_categories": sorted(OOD_CATEGORIES),
        "splits": {},
        "test_total": {
            "contexts": len({row["context_id"] for row in test_rows}),
            "tasks": len(test_rows),
        },
    }
    for split_name, rows in split_rows.items():
        by_cat: dict[str, dict[str, int]] = {}
        for row in rows:
            stats = by_cat.setdefault(row["category"], {"contexts": 0, "tasks": 0})
            stats["tasks"] += 1
        for category in by_cat:
            by_cat[category]["contexts"] = len({row["context_id"] for row in rows if row["category"] == category})
        summary["splits"][split_name] = {
            "contexts": len({row["context_id"] for row in rows}),
            "tasks": len(rows),
            "by_category": by_cat,
        }
    (out / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def normalize_model_name(name: str) -> str:
    if name == "claude-sonnet-4.5":
        raise ValueError("Endpoint model name is 'claude-sonnet-4-5', not 'claude-sonnet-4.5'.")
    return name


def cmd_check_models(args: argparse.Namespace) -> int:
    ok = True
    for model_name in args.models:
        try:
            model_name = normalize_model_name(model_name)
            client = WorkerClient(model=model_name, timeout_sec=args.timeout_sec, max_retries=2)
            result = client.chat([{"role": "user", "content": "Return exactly: pong"}], max_tokens=32, temperature=0.0)
            content = (result.content or "").strip()
            print(json.dumps({"model": model_name, "served_model": result.model, "ok": bool(content), "content": content}, ensure_ascii=False))
            if not content:
                ok = False
        except Exception as exc:
            ok = False
            print(json.dumps({"model": model_name, "ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
    return 0 if ok else 1


def inject_skill(messages: list[dict[str, str]], skill_text: str, method: str) -> list[dict[str, str]]:
    if not skill_text.strip():
        return list(messages)
    instruction = (
        "You may use the following generated skill when answering the user task. "
        "The skill is guidance derived from the same context type; obey the actual user task and context if there is any conflict.\n\n"
        f"### Skill Method: {method}\n\n{skill_text.strip()}"
    )
    output = [dict(m) for m in messages]
    for msg in output:
        if msg.get("role") == "system":
            msg["content"] = msg.get("content", "") + "\n\n" + instruction
            return output
    return [{"role": "system", "content": instruction}, *output]


def load_skill(skill_dir: Path | None, context_id: str) -> tuple[str, str | None]:
    if skill_dir is None:
        return "", None
    path = skill_dir / context_id / "SKILL.md"
    if not path.exists():
        raise FileNotFoundError(f"missing skill for context {context_id}: {path}")
    return path.read_text(encoding="utf-8"), str(path)


def grade_answer(worker: WorkerClient, row: dict[str, Any], answer: str, judge_model: str) -> dict[str, Any]:
    rubrics = row["rubrics"]
    judge_max_tokens = int(os.environ.get("CL_BENCH_JUDGE_MAX_TOKENS", "8192"))
    judge_timeout_sec = int(os.environ.get("CL_BENCH_JUDGE_TIMEOUT_SEC", str(worker.timeout_sec)))
    judge_max_retries = int(os.environ.get("CL_BENCH_JUDGE_MAX_RETRIES", "1"))
    judge_hard_timeout_sec = float(os.environ.get("CL_BENCH_JUDGE_HARD_TIMEOUT_SEC", "240"))
    judge_deadline = time.time() + judge_hard_timeout_sec if judge_hard_timeout_sec > 0 else None
    judge_client = WorkerClient(model=judge_model, timeout_sec=judge_timeout_sec, max_retries=judge_max_retries)
    payload = {
        "task_metadata": row.get("metadata", {}),
        "conversation": row["messages"],
        "answer": answer,
        "rubrics": rubrics,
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
    fallback_models = [
        model.strip()
        for model in os.environ.get("CL_BENCH_FALLBACK_JUDGE_MODELS", "").split(",")
        if model.strip() and model.strip() != judge_model
    ]
    judge_models = [judge_model, *fallback_models]
    attempts_per_model = int(os.environ.get("CL_BENCH_JUDGE_ATTEMPTS_PER_MODEL", "2"))
    last_error = ""
    last_content = ""
    result_model = judge_model
    result_latency = 0.0
    judged: dict[str, Any] | None = None
    for active_judge_model in judge_models:
        for attempt in range(1, attempts_per_model + 1):
            if judge_deadline is not None and time.time() >= judge_deadline:
                last_error = f"judge hard timeout exceeded after {judge_hard_timeout_sec:.1f}s"
                print(
                    f"[judge_hard_timeout] task_id={row.get('task_id')} "
                    f"requested_model={active_judge_model} error={last_error}",
                    flush=True,
                )
                break
            try:
                result = judge_client.chat(
                    [
                        {"role": "system", "content": CL_BENCH_JUDGE_SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                    ],
                    max_tokens=judge_max_tokens,
                    temperature=0.0,
                    model=active_judge_model,
                )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                result_model = active_judge_model
                result_latency = 0.0
                last_content = ""
                print(
                    f"[judge_model_error] task_id={row.get('task_id')} attempt={attempt}/{attempts_per_model} "
                    f"requested_model={active_judge_model} error={last_error}",
                    flush=True,
                )
                time.sleep(min(2 * attempt, 10))
                continue
            result_model = result.model or active_judge_model
            result_latency = result.latency_sec
            last_content = result.content or ""
            try:
                judged = _extract_json(last_content)
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                print(
                    f"[judge_retry] task_id={row.get('task_id')} attempt={attempt}/{attempts_per_model} "
                    f"requested_model={active_judge_model} served_model={result_model} "
                    f"parse_error={last_error} content_prefix={last_content[:120]!r}",
                    flush=True,
                )
                time.sleep(min(2 * attempt, 10))
        if judge_deadline is not None and time.time() >= judge_deadline:
            break
        if judged is not None:
            break

    if judged is None:
        normalized = [
            {
                "index": idx,
                "passed": False,
                "evidence": f"Judge did not return parseable JSON after retries: {last_error}",
            }
            for idx, _ in enumerate(rubrics)
        ]
        return {
            "score": 0.0,
            "requirement_status": ["no" for _ in normalized],
            "grading_rationale": "Judge parse failure after retries; marked as failed to keep the run resumable.",
            "rubric_results": normalized,
            "judge_model": result_model,
            "judge_requested_model": judge_model,
            "judge_fallback_models": fallback_models,
            "judge_latency_sec": result_latency,
            "judge_max_tokens": judge_max_tokens,
            "judge_error": last_error,
            "judge_raw_prefix": last_content[:1000],
        }

    raw_results = judged.get("rubric_results", [])
    normalized: list[dict[str, Any]] = []
    if isinstance(raw_results, list):
        for idx, item in enumerate(raw_results[: len(rubrics)]):
            if not isinstance(item, dict):
                item = {}
            normalized.append(
                {
                    "index": int(item.get("index", idx)),
                    "passed": bool(item.get("passed", False)),
                    "evidence": str(item.get("evidence", "")),
                }
            )
    while len(normalized) < len(rubrics):
        normalized.append(
            {
                "index": len(normalized),
                "passed": False,
                "evidence": "Judge did not return a result for this rubric.",
            }
        )
    passed = sum(1 for item in normalized if item["passed"])
    score = passed / len(rubrics) if rubrics else 1.0
    return {
        "score": score,
        "requirement_status": ["yes" if item["passed"] else "no" for item in normalized],
        "grading_rationale": str(judged.get("summary", "")),
        "rubric_results": normalized,
        "judge_model": result_model,
        "judge_requested_model": judge_model,
        "judge_fallback_models": fallback_models,
        "judge_latency_sec": result_latency,
        "judge_max_tokens": judge_max_tokens,
    }


def task_key(row: dict[str, Any]) -> str:
    if row.get("idx") is not None:
        return f"idx:{row['idx']}"
    return f"task:{row.get('task_id')}|context:{row.get('context_id')}"


def existing_task_keys(path: Path) -> set[str]:
    return {task_key(row) for row in read_jsonl(path) if row.get("task_id") or row.get("idx") is not None}


def cmd_infer_eval(args: argparse.Namespace) -> int:
    tasks = read_jsonl(Path(args.tasks_jsonl))
    if args.max_tasks:
        tasks = tasks[: args.max_tasks]
    out = Path(args.output_dir)
    pred_path = out / "predictions" / f"{args.worker_model}.jsonl"
    graded_path = out / "graded" / f"{args.worker_model}.jsonl"
    completed = existing_task_keys(graded_path) if args.resume else set()
    skill_dir = Path(args.skill_dir) if args.skill_dir else None
    judge_model = args.judge_model or os.environ.get("CL_BENCH_JUDGE_MODEL") or get_settings().transition_verifier_model
    if not judge_model:
        raise ValueError("CL_BENCH_JUDGE_MODEL or --judge-model is required")

    worker = WorkerClient(model=args.worker_model, timeout_sec=args.timeout_sec)
    total_tasks = len(tasks)
    completed_before = len(completed)
    pending_before = sum(1 for row in tasks if task_key(row) not in completed)
    print(
        f"[resume] method={args.method} worker={args.worker_model} "
        f"completed={completed_before}/{total_tasks} pending={pending_before} "
        f"workers={args.workers} graded_path={graded_path}",
        flush=True,
    )
    pending_rows = [row for row in tasks if task_key(row) not in completed]
    if not pending_rows:
        print(f"[resume] nothing pending for method={args.method} worker={args.worker_model}", flush=True)
        return 0

    write_lock = threading.Lock()
    progress_lock = threading.Lock()
    done = 0

    def process_one(row: dict[str, Any]) -> dict[str, Any]:
        skill_text, skill_ref = load_skill(skill_dir, row["context_id"])
        messages = inject_skill(row["messages"], skill_text, args.method)
        started = time.time()
        try:
            answer = worker.chat(messages, max_tokens=args.max_tokens, temperature=args.temperature, model=args.worker_model)
        except Exception as exc:
            worker_error = f"{type(exc).__name__}: {exc}"
            rubric_results = [
                {
                    "index": idx,
                    "passed": False,
                    "evidence": f"Worker model failed before producing an answer: {worker_error}",
                }
                for idx, _ in enumerate(row["rubrics"])
            ]
            return {
                "idx": row["idx"],
                "task_id": row["task_id"],
                "context_id": row["context_id"],
                "split": row["split"],
                "category": row["category"],
                "messages": row["messages"],
                "rubrics": row["rubrics"],
                "model_output": "",
                "method": args.method,
                "skill_generator_model": args.skill_generator_model if skill_ref else None,
                "worker_model": args.worker_model,
                "skill_ref": skill_ref,
                "served_worker_model": None,
                "answer_latency_sec": 0.0,
                "worker_error": worker_error,
                "score": 0.0,
                "requirement_status": ["no" for _ in rubric_results],
                "grading_rationale": "Worker model failed; marked as failed to keep the run resumable.",
                "rubric_results": rubric_results,
                "judge_model": None,
                "judge_requested_model": judge_model,
                "judge_fallback_models": [],
                "judge_latency_sec": 0.0,
                "judge_max_tokens": int(os.environ.get("CL_BENCH_JUDGE_MAX_TOKENS", "8192")),
                "judge_error": "skipped because worker model failed",
                "judge_raw_prefix": "",
                "_elapsed_sec": time.time() - started,
            }
        prediction = {
            "idx": row["idx"],
            "task_id": row["task_id"],
            "context_id": row["context_id"],
            "split": row["split"],
            "category": row["category"],
            "messages": row["messages"],
            "rubrics": row["rubrics"],
            "model_output": answer.content,
            "method": args.method,
            "skill_generator_model": args.skill_generator_model if skill_ref else None,
            "worker_model": args.worker_model,
            "skill_ref": skill_ref,
            "served_worker_model": answer.model,
            "answer_latency_sec": answer.latency_sec,
        }
        graded = dict(prediction)
        graded.update(grade_answer(worker, row, answer.content, judge_model))
        graded["_elapsed_sec"] = time.time() - started
        return graded

    def commit_one(graded: dict[str, Any]) -> None:
        nonlocal done
        prediction = {k: v for k, v in graded.items() if k not in {"score", "requirement_status", "grading_rationale", "rubric_results", "judge_model", "judge_requested_model", "judge_fallback_models", "judge_latency_sec", "judge_max_tokens", "judge_error", "judge_raw_prefix", "_elapsed_sec"}}
        with write_lock:
            append_jsonl(pred_path, prediction)
            clean_graded = dict(graded)
            elapsed = float(clean_graded.pop("_elapsed_sec", 0.0))
            append_jsonl(graded_path, clean_graded)
        with progress_lock:
            done += 1
            global_done = completed_before + done
            print(
                f"[{args.method}] {args.worker_model} graded_total {global_done}/{total_tasks} "
                f"new {done}/{pending_before} task_id={graded['task_id']} "
                f"score={float(graded.get('score', 0.0)):.3f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    if args.workers <= 1:
        for row in pending_rows:
            commit_one(process_one(row))
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            future_to_task = {executor.submit(process_one, row): row["task_id"] for row in pending_rows}
            for future in as_completed(future_to_task):
                task_id = future_to_task[future]
                try:
                    commit_one(future.result())
                except Exception as exc:
                    print(f"[task_error] method={args.method} worker={args.worker_model} task_id={task_id} error={type(exc).__name__}: {exc}", flush=True)
                    raise

    print(f"predictions={pred_path}")
    print(f"graded={graded_path}")
    return 0


def cmd_summarize(args: argparse.Namespace) -> int:
    out = Path(args.output_dir)
    graded_dir = out / "graded"
    summary: dict[str, Any] = {"output_dir": str(out), "models": {}}
    for path in sorted(graded_dir.glob("*.jsonl")):
        rows = read_jsonl(path)
        total = len(rows)
        mean = sum(float(row.get("score", 0.0)) for row in rows) / total if total else 0.0
        passed = sum(1 for row in rows if float(row.get("score", 0.0)) >= 1.0)
        by_split: dict[str, dict[str, Any]] = {}
        by_category: dict[str, dict[str, Any]] = {}
        for key, bucket in (("split", by_split), ("category", by_category)):
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                groups[str(row.get(key, "unknown"))].append(row)
            for group_name, group_rows in groups.items():
                bucket[group_name] = {
                    "n": len(group_rows),
                    "mean_score": sum(float(row.get("score", 0.0)) for row in group_rows) / len(group_rows),
                    "pass_rate": sum(1 for row in group_rows if float(row.get("score", 0.0)) >= 1.0) / len(group_rows),
                }
        summary["models"][path.stem] = {
            "n": total,
            "mean_score": mean,
            "pass_rate": passed / total if total else 0.0,
            "by_split": by_split,
            "by_category": by_category,
        }
    summary_path = out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CL-Bench evaluation utilities for Skill-Alpha")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare")
    p.add_argument("--input-jsonl", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_SCRATCH)
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("check-models")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--timeout-sec", type=int, default=60)
    p.set_defaults(func=cmd_check_models)

    p = sub.add_parser("infer-eval")
    p.add_argument("--tasks-jsonl", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--method", default="skill_alpha", choices=["skill_alpha"])
    p.add_argument("--worker-model", required=True)
    p.add_argument("--skill-dir", default=None)
    p.add_argument("--skill-generator-model", default=os.environ.get("SKILL_UPDATE_MODEL", ""))
    p.add_argument("--judge-model", default=None)
    p.add_argument("--max-tasks", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--timeout-sec", type=int, default=120)
    p.add_argument("--workers", type=int, default=int(os.environ.get("CL_BENCH_EVAL_WORKERS", "1")))
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    p.set_defaults(func=cmd_infer_eval)

    p = sub.add_parser("summarize")
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=cmd_summarize)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
