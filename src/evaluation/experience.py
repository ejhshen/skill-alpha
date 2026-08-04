#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for root in (PROJECT_ROOT, SRC_ROOT):
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

from skill_alpha_env.config import Settings, get_settings
from skill_alpha_env.worker.client import WorkerClient

GROUP_DOMAINS = {
    "tau2_airline": "airline",
    "tau2_retail": "retail",
    "tau2_telecom": "telecom",
}
TAU2_SKILL_TEXT = ""
TAU2_SKILL_CONTEXT = threading.local()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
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


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in str(value))


def tau2_model_name(name: str) -> str:
    return name if "/" in name else f"openai/{name}"


def inject_skill(prompt: str, skill_text: str | None, method: str, group: str) -> str:
    if not skill_text:
        return prompt
    return f"""## Reusable Skill Guidance
Use the following Skill-Alpha output as reusable guidance. Obey the benchmark
task and environment constraints, and do not assume unsupported test answers.

<skills>
{skill_text.strip()}
</skills>

## Official Benchmark Task
{prompt}"""


def eval_spreadsheet_task(
    settings: Settings,
    task: Any,
    method: str,
    group: str,
    worker_model: str,
    skill_text: str | None,
    skill_ref: str | None,
    run_root: Path,
    max_turns: int,
    skill_model: str | None = None,
) -> dict[str, Any]:
    from skill_alpha_env.benchmarks.spreadsheet import SpreadsheetBenchDataset
    from skill_alpha_env.benchmarks.spreadsheet_runtime import (
        ExecResult,
        _build_official_prompt,
        _execute_action,
        _load_compare_workbooks,
        _load_prompt_format,
        _official_eval,
        _parse_react_response,
        _task_files,
    )

    dataset = SpreadsheetBenchDataset(settings.spreadsheet_bench_tar)
    safe_task = safe_name(task.task_id)
    runtime_root = run_root / "runtime" / "spreadsheetbench" / safe_task / safe_name(worker_model)
    if runtime_root.exists():
        shutil.rmtree(runtime_root)
    input_file, output_xlsx, golden_file = _task_files(dataset, task, runtime_root)
    work_dir = input_file.parent
    prompt = inject_skill(
        _build_official_prompt(_load_prompt_format(), task, input_file, output_xlsx, max_turns),
        skill_text,
        method,
        group,
    )
    messages = [{"role": "user", "content": prompt}]
    worker = WorkerClient(settings=settings, model=worker_model, timeout_sec=180)
    compare_workbooks = _load_compare_workbooks()
    steps: list[dict[str, Any]] = []
    final: dict[str, Any] = {"ok": False, "score": 0.0, "feedback": "not evaluated", "metadata": {}}
    for turn in range(max_turns):
        result = worker.chat(messages, max_tokens=1200, temperature=0.0)
        thought, action, is_complete, parse_error = _parse_react_response(result.content)
        if parse_error:
            exec_result = ExecResult(False, "", parse_error, -1)
        elif is_complete:
            exec_result = ExecResult(True, "[TASK_COMPLETE]", "", 0)
        else:
            exec_result = _execute_action(action, work_dir)
        final = _official_eval(compare_workbooks, task, golden_file, output_xlsx)
        observation = (
            f"stdout:\n{exec_result.stdout}\n\nstderr:\n{exec_result.stderr}\n\n"
            f"return_code={exec_result.return_code} success={exec_result.success}"
        )
        steps.append(
            {
                "i": turn,
                "response": result.content,
                "thought": thought,
                "action": action,
                "observation": observation,
                "env": final,
                "latency_sec": result.latency_sec,
            }
        )
        if is_complete or output_xlsx.exists():
            break
        messages.append({"role": "assistant", "content": result.content})
        messages.append({"role": "user", "content": f"Observation:\n{observation}"})

    pred_path = run_root / "predictions" / group / safe_name(worker_model) / f"{safe_task}.json"
    write_json(
        pred_path,
        {
            "task_id": task.task_id,
            "benchmark": "spreadsheetbench",
            "method": method,
            "worker_model": worker_model,
            "skill_ref": skill_ref,
            "steps": steps,
            "final": final,
            "artifacts": {
                "work_dir": str(work_dir),
                "output_file": str(output_xlsx),
                "golden_file": str(golden_file),
            },
        },
    )
    return {
        "task_id": task.task_id,
        "benchmark": "spreadsheetbench",
        "domain": "spreadsheet",
        "split": "test",
        "method": method,
        "skill_generator_model": skill_model,
        "worker_model": worker_model,
        "skill_ref": skill_ref,
        "prediction_ref": str(pred_path),
        "score": final.get("score"),
        "ok": bool(final.get("ok")),
        "feedback": final.get("feedback"),
        "raw_eval_ref": str(pred_path),
    }


def ensure_tau2(settings: Settings) -> None:
    tau2_src = os.environ.get("TAU2_SRC", "").strip()
    if tau2_src and tau2_src not in sys.path:
        sys.path.insert(0, tau2_src)
    os.environ["OPENAI_API_KEY"] = settings.openai_api_key
    os.environ["OPENAI_API_BASE"] = settings.openai_base_url
    os.environ["OPENAI_BASE_URL"] = settings.openai_base_url


def configure_tau2_judge() -> None:
    import tau2.config as tau2_config
    import tau2.evaluator.evaluator_nl_assertions as nl_assertions

    model = os.environ.get("TAU2_NL_ASSERTION_MODEL", "")
    if not model:
        raise ValueError("TAU2_NL_ASSERTION_MODEL is required")
    tau2_config.DEFAULT_LLM_NL_ASSERTIONS = model
    nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = model


def register_tau2_skill_agent() -> str:
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT, LLMAgent
    from tau2.registry import registry

    name = "skill_alpha_skill_agent"
    if registry.get_agent_factory(name) is not None:
        return name

    class SkillInjectedLLMAgent(LLMAgent):
        @property
        def system_prompt(self) -> str:
            base = SYSTEM_PROMPT.format(
                domain_policy=self.domain_policy,
                agent_instruction=AGENT_INSTRUCTION,
            )
            skill_text = getattr(TAU2_SKILL_CONTEXT, "text", TAU2_SKILL_TEXT) or ""
            if not skill_text.strip():
                return base
            return (
                base
                + "\n\n<skills>\n"
                + skill_text.strip()
                + "\n</skills>\nUse the skill as reusable guidance while obeying the policy above."
            )

    def create_skill_agent(tools, domain_policy, **kwargs):
        return SkillInjectedLLMAgent(
            tools=tools,
            domain_policy=domain_policy,
            llm=kwargs.get("llm"),
            llm_args=kwargs.get("llm_args"),
        )

    registry.register_agent_factory(create_skill_agent, name)
    return name


def eval_tau2_task(
    settings: Settings,
    domain: str,
    task: Any,
    method: str,
    group: str,
    worker_model: str,
    skill_text: str | None,
    skill_ref: str | None,
    run_root: Path,
    max_steps: int,
    seed: int,
    skill_model: str | None = None,
) -> dict[str, Any]:
    ensure_tau2(settings)
    configure_tau2_judge()
    from tau2.data_model.simulation import TextRunConfig
    from tau2.evaluator.evaluator import EvaluationType
    from tau2.runner import run_single_task

    global TAU2_SKILL_TEXT
    TAU2_SKILL_TEXT = skill_text or ""
    TAU2_SKILL_CONTEXT.text = skill_text or ""
    agent_name = register_tau2_skill_agent() if skill_text else "llm_agent"
    user_model = os.environ.get("TAU2_USER_MODEL", "")
    if not user_model:
        raise ValueError("TAU2_USER_MODEL is required")
    config = TextRunConfig(
        domain=domain,
        agent=agent_name,
        llm_agent=tau2_model_name(worker_model),
        llm_user=tau2_model_name(user_model),
        max_steps=max_steps,
        seed=seed,
        max_errors=10,
        enforce_communication_protocol=False,
    )
    save_dir = run_root / "runtime" / group / safe_name(worker_model)
    save_dir.mkdir(parents=True, exist_ok=True)
    simulation = run_single_task(
        config,
        task,
        seed=seed,
        evaluation_type=EvaluationType.ALL,
        save_dir=save_dir,
        verbose_logs=True,
    )
    raw = simulation.model_dump(mode="json") if hasattr(simulation, "model_dump") else simulation.dict()
    reward_info = raw.get("reward_info") or {}
    reward = reward_info.get("reward")
    pred_path = run_root / "predictions" / group / safe_name(worker_model) / f"{safe_name(str(task.id))}.json"
    write_json(pred_path, raw)
    return {
        "task_id": str(task.id),
        "benchmark": "tau2_bench",
        "domain": domain,
        "split": "test",
        "method": method,
        "skill_generator_model": skill_model,
        "worker_model": worker_model,
        "skill_ref": skill_ref,
        "prediction_ref": str(pred_path),
        "score": float(reward) if isinstance(reward, (int, float, bool)) else reward,
        "ok": bool(reward == 1 or reward is True),
        "feedback": "tau2 official reward_info",
        "raw_eval_ref": str(pred_path),
        "reward_info": reward_info,
    }


def get_spreadsheet_tasks(settings: Settings, max_tasks: int, selection: str | None = None) -> list[Any]:
    from skill_alpha_env.benchmarks.spreadsheet import SpreadsheetBenchDataset

    tasks = SpreadsheetBenchDataset(settings.spreadsheet_bench_tar).split_tasks("test")
    explicit_ids = [
        item.strip()
        for item in os.environ.get("SKILL_ALPHA_SPREADSHEET_TASK_IDS", "").split(",")
        if item.strip()
    ]
    if explicit_ids:
        by_id = {str(task.task_id): task for task in tasks}
        tasks = [by_id[task_id] for task_id in explicit_ids if task_id in by_id]
    elif (selection or os.environ.get("SKILL_ALPHA_SPREADSHEET_TASK_SELECTION", "first")) == "shortest":
        tasks = sorted(
            tasks,
            key=lambda task: (
                len(str(getattr(task, "instruction", "") or "")),
                str(getattr(task, "task_id", "")),
            ),
        )
    return tasks[:max_tasks] if max_tasks > 0 else tasks


def get_tau2_tasks(settings: Settings, domain: str, max_tasks: int) -> list[Any]:
    ensure_tau2(settings)
    from tau2.runner import get_tasks

    tasks = get_tasks(domain, task_split_name="test")
    return tasks[:max_tasks] if max_tasks > 0 else tasks


def load_skill(run_root: Path, group: str, skill_model: str) -> tuple[str | None, str | None]:
    path = run_root / "skills" / safe_name(skill_model) / group / "SKILL.md"
    if not path.exists():
        return None, None
    return path.read_text(encoding="utf-8"), str(path)


def eval_group(
    group: str,
    run_root: Path,
    worker_model: str,
    skill_model: str,
    max_tasks: int,
    workers: int,
    spreadsheet_max_turns: int,
    tau2_max_steps: int,
    seed: int,
) -> None:
    settings = get_settings(PROJECT_ROOT / ".env")
    skill_text, skill_ref = load_skill(run_root, group, skill_model)
    if not skill_text:
        raise FileNotFoundError(f"missing generated skill for {group} under {run_root}")
    graded_path = run_root / "graded" / group / f"{safe_name(worker_model)}.jsonl"
    done = {str(row.get("task_id")) for row in read_jsonl(graded_path)}
    started = time.time()
    if group == "spreadsheetbench":
        tasks = [task for task in get_spreadsheet_tasks(settings, max_tasks) if str(task.task_id) not in done]

        def run_one(task: Any) -> dict[str, Any]:
            return eval_spreadsheet_task(
                settings,
                task,
                "skill_alpha",
                group,
                worker_model,
                skill_text,
                skill_ref,
                run_root,
                spreadsheet_max_turns,
                skill_model,
            )
    else:
        domain = GROUP_DOMAINS[group]
        tasks = [task for task in get_tau2_tasks(settings, domain, max_tasks) if str(task.id) not in done]

        def run_one(task: Any) -> dict[str, Any]:
            return eval_tau2_task(
                settings,
                domain,
                task,
                "skill_alpha",
                group,
                worker_model,
                skill_text,
                skill_ref,
                run_root,
                tau2_max_steps,
                seed,
                skill_model,
            )
    total = len(done) + len(tasks)
    if not tasks:
        print(f"[skill_alpha][{group}][{worker_model}] resume_skip all_done={len(done)}", flush=True)
        return
    finished = len(done)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(run_one, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            task_id = str(getattr(task, "task_id", getattr(task, "id", "unknown")))
            try:
                row = future.result()
            except Exception as exc:
                row = {
                    "task_id": task_id,
                    "benchmark": "spreadsheetbench" if group == "spreadsheetbench" else "tau2_bench",
                    "domain": "spreadsheet" if group == "spreadsheetbench" else GROUP_DOMAINS[group],
                    "split": "test",
                    "method": "skill_alpha",
                    "skill_generator_model": skill_model,
                    "worker_model": worker_model,
                    "skill_ref": skill_ref,
                    "prediction_ref": None,
                    "score": 0.0,
                    "ok": False,
                    "feedback": f"evaluation_error: {type(exc).__name__}: {exc}",
                    "raw_eval_ref": None,
                }
            append_jsonl(graded_path, row)
            finished += 1
            print(
                f"[skill_alpha][{group}][{worker_model}] {finished}/{total} "
                f"task_id={row.get('task_id')} score={row.get('score')} "
                f"ok={row.get('ok')} elapsed={time.time() - started:.1f}s",
                flush=True,
            )


def summarize(run_root: Path) -> dict[str, Any]:
    summary: dict[str, Any] = {"run_root": str(run_root), "groups": {}}
    for graded in sorted((run_root / "graded").glob("*/*.jsonl")):
        group = graded.parent.name
        worker = graded.stem
        rows = read_jsonl(graded)
        scores = [float(row["score"]) for row in rows if isinstance(row.get("score"), (int, float, bool))]
        summary["groups"].setdefault(group, {})[worker] = {
            "count": len(rows),
            "ok": sum(1 for row in rows if row.get("ok")),
            "avg_score": sum(scores) / len(scores) if scores else None,
        }
    write_json(run_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Skill-Alpha on SpreadsheetBench and tau2-bench.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("eval")
    run.add_argument("--groups", default="spreadsheetbench,tau2_airline,tau2_retail,tau2_telecom")
    run.add_argument("--run-root", type=Path, required=True)
    run.add_argument("--worker-model", required=True)
    run.add_argument("--skill-model", required=True)
    run.add_argument("--max-tasks", type=int, default=0)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--spreadsheet-max-turns", type=int, default=50)
    run.add_argument("--tau2-max-steps", type=int, default=50)
    run.add_argument("--seed", type=int, default=42)
    summary_parser = sub.add_parser("summarize")
    summary_parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.run_root)
        return 0
    for group in [item for item in args.groups.split(",") if item]:
        eval_group(
            group,
            args.run_root,
            args.worker_model,
            args.skill_model,
            args.max_tasks,
            args.workers,
            args.spreadsheet_max_turns,
            args.tau2_max_steps,
            args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
