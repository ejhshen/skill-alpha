from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import queue
import re
import signal
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError, as_completed
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from skill_alpha_env.config import get_settings
from skill_alpha_env.worker.client import WorkerClient
from skill_alpha_rl.judge_prompts import (
    CL_BENCH_JUDGE_INSTRUCTION,
    CL_BENCH_JUDGE_SYSTEM_PROMPT,
)
from skill_alpha_rl.skill_actions import (
    apply_action,
    parse_skill_manager_output_strict,
    validate_action_schema,
)
from skill_alpha_rl.skill_quality import check_skill_edit_quality

PROJECT_DIR = Path(os.environ.get("SKILL_ALPHA_ROOT", Path(__file__).resolve().parents[2])).resolve()
DEFAULT_CACHE_ROOT = PROJECT_DIR / "outputs" / "rl_cache"


@dataclass
class RewardResult:
    score: float
    action_type: str
    action_valid: bool
    decision_source: str
    current_skill_chars: int
    candidate_skill_chars: int
    old_score: float = 0.0
    new_score: float = 0.0
    reward_error: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_extra_info(self) -> dict[str, Any]:
        return {
            "score": float(self.score),
            "acc": float(self.score),
            "action_type": self.action_type,
            "action_valid": bool(self.action_valid),
            "decision_source": self.decision_source,
            "current_skill_chars": int(self.current_skill_chars),
            "candidate_skill_chars": int(self.candidate_skill_chars),
            "old_score": float(self.old_score),
            "new_score": float(self.new_score),
            "reward_error": self.reward_error,
            "reward_extra_json": json.dumps(self.extra, ensure_ascii=False)[:8000],
        }


def finalize_group_noop_rewards(outputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign NOOP rewards after all sampled actions in a rollout group finish.

    A valid NOOP receives reward 1 only when no valid non-NOOP candidate in the
    same rollout group improves over the control skill. Items without a group id
    remain at reward 0 rather than receiving an ungrounded fallback reward.
    """
    grouped: dict[str, list[dict[str, Any]]] = {}
    for output in outputs:
        info = output.get("reward_extra_info") or {}
        group_id = str(info.get("reward_group_id") or "")
        if group_id:
            grouped.setdefault(group_id, []).append(output)

    for group_outputs in grouped.values():
        has_improving_edit = any(
            str((item.get("reward_extra_info") or {}).get("action_type", "")).upper() != "NOOP"
            and bool((item.get("reward_extra_info") or {}).get("action_valid", False))
            and float(item.get("reward_score", 0.0)) > 0.0
            for item in group_outputs
        )
        for item in group_outputs:
            info = item.get("reward_extra_info") or {}
            info["group_has_improving_edit"] = has_improving_edit
            item["reward_extra_info"] = info
            if str(info.get("action_type", "")).upper() != "NOOP":
                continue
            if info.get("decision_source") != "noop_pending_group_comparison":
                continue
            reward = 0.0 if has_improving_edit else 1.0
            decision_source = (
                "noop_group_blocked_by_improving_edit"
                if has_improving_edit
                else "noop_group_fallback"
            )
            item["reward_score"] = reward
            info["score"] = reward
            info["acc"] = reward
            info["decision_source"] = decision_source
            item["reward_extra_info"] = info

    for item in outputs:
        info = item.get("reward_extra_info") or {}
        if (
            str(info.get("action_type", "")).upper() == "NOOP"
            and info.get("decision_source") == "noop_pending_group_comparison"
        ):
            item["reward_score"] = 0.0
            info["score"] = 0.0
            info["acc"] = 0.0
            info["decision_source"] = "noop_missing_group_id"
            info["group_has_improving_edit"] = False
            item["reward_extra_info"] = info
        else:
            info.setdefault("group_has_improving_edit", False)
            item["reward_extra_info"] = info
    return outputs




def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if hasattr(value, "tolist"):
        try:
            return jsonable(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def _safe_path_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "unknown")).strip("_") or "unknown"


def _stable_hash(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _worker_settings(settings: Any) -> Any:
    """Use a separate OpenAI-compatible endpoint for RL worker rollouts.

    The judge/verifier and worker may use independent endpoints.
    """
    base_url = os.environ.get("SKILL_ALPHA_RL_WORKER_BASE_URL", "").rstrip("/")
    api_key = os.environ.get("SKILL_ALPHA_RL_WORKER_API_KEY", "")
    if not base_url:
        return settings
    return replace(
        settings,
        openai_base_url=base_url,
        openai_api_key=api_key or settings.openai_api_key or "dummy",
    )


def _cache_path(cache_root: Path, key: str) -> Path:
    return cache_root / key[:2] / f"{key}.json"


def _read_cache(path: Path) -> RewardResult | None:
    if not path.exists():
        return None
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
        return RewardResult(**row)
    except Exception:
        return None


def _write_cache(path: Path, result: RewardResult) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.__dict__, ensure_ascii=False, indent=2), encoding="utf-8")


def _extract_messages_text(messages: list[dict[str, str]], max_chars: int = 24000) -> str:
    text = "\n\n".join(f"{msg.get('role', 'unknown')}:\n{msg.get('content', '')}" for msg in messages)
    return text[:max_chars]


def _extract_json(text: str) -> dict[str, Any]:
    text = str(text or "").strip()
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


def _inject_skill(messages: list[dict[str, str]], skill_text: str) -> list[dict[str, str]]:
    if not skill_text.strip():
        return list(messages)
    instruction = (
        "Use the following SKILL.md as reusable guidance. Obey the task instructions and do not copy unsupported facts from the skill.\n\n<skills>\n"
        + skill_text.strip()
        + "\n</skills>"
    )
    output = [dict(m) for m in messages]
    for msg in output:
        if msg.get("role") == "system":
            msg["content"] = msg.get("content", "") + "\n\n" + instruction
            return output
    return [{"role": "system", "content": instruction}, *output]


def _score_cl_answer(worker: WorkerClient, task: dict[str, Any], answer: str, judge_model: str) -> tuple[float, dict[str, Any]]:
    rubrics = task.get("rubrics") or []
    if not rubrics:
        return 0.0, {"error": "missing rubrics"}
    payload = {
        "task_metadata": {
            "task_id": task.get("task_id"),
            "context_id": task.get("context_id"),
            "category": task.get("category"),
            "split": task.get("split"),
        },
        "conversation": _extract_messages_text(task.get("messages") or []),
        "answer": answer,
        "rubrics": rubrics,
        "output_schema": {
            "rubric_results": [
                {"index": "0-based rubric index", "passed": "boolean", "evidence": "short explanation"}
            ],
            "summary": "short explanation",
        },
        "instruction": CL_BENCH_JUDGE_INSTRUCTION,
    }
    judge_max_tokens = int(os.environ.get("CL_BENCH_JUDGE_MAX_TOKENS", "4096"))
    result = worker.chat(
        [
            {"role": "system", "content": CL_BENCH_JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        max_tokens=judge_max_tokens,
        temperature=0.0,
        model=judge_model,
    )
    try:
        judged = _extract_json(result.content)
    except Exception as exc:
        normalized = [
            {
                "index": idx,
                "passed": False,
                "evidence": f"judge returned invalid JSON: {type(exc).__name__}",
            }
            for idx in range(len(rubrics))
        ]
        return 0.0, {
            "rubric_results": normalized,
            "judge": {},
            "judge_model": result.model or judge_model,
            "judge_parse_error": str(exc),
            "judge_raw": (result.content or "")[:4000],
        }
    rubric_results = judged.get("rubric_results") or []
    passed = 0
    normalized = []
    for idx, item in enumerate(rubric_results[: len(rubrics)]):
        item = item if isinstance(item, dict) else {}
        ok = bool(item.get("passed", False))
        passed += int(ok)
        normalized.append({"index": int(item.get("index", idx)), "passed": ok, "evidence": str(item.get("evidence", ""))})
    while len(normalized) < len(rubrics):
        normalized.append({"index": len(normalized), "passed": False, "evidence": "missing judge result"})
    score = passed / len(rubrics) if rubrics else 0.0
    return score, {"rubric_results": normalized, "judge": judged, "judge_model": result.model or judge_model}


def _eval_cl_skill(task: dict[str, Any], skill_text: str, worker_model: str, judge_model: str) -> tuple[float, dict[str, Any]]:
    settings = get_settings(PROJECT_DIR / ".env")
    worker = WorkerClient(settings=_worker_settings(settings), model=worker_model, timeout_sec=180)
    judge = WorkerClient(settings=settings, model=judge_model, timeout_sec=180)
    answer = worker.chat(_inject_skill(task.get("messages") or [], skill_text), max_tokens=1600, temperature=0.0).content
    score, judge_result = _score_cl_answer(judge, task, answer, judge_model)
    return score, {"answer": answer[:4000], **judge_result}


def _decode_json_field(value: Any) -> Any:
    if isinstance(value, str) and value.strip().startswith(("{", "[")):
        try:
            return json.loads(value)
        except Exception:
            return value
    return value


def _get_target_action(extra_info: dict[str, Any], ground_truth: dict[str, Any]) -> dict[str, Any] | None:
    target = extra_info.get("target_action") or ground_truth.get("target_action")
    if target is None:
        target = _decode_json_field(extra_info.get("target_action_json") or ground_truth.get("target_action_json"))
    return target if isinstance(target, dict) else None


def _target_action_reward(action: dict[str, Any], target_action: dict[str, Any] | None) -> tuple[float, dict[str, Any]]:
    if not target_action:
        return 0.0, {"error": "missing target_action"}
    pred_type = str(action.get("action", "NOOP")).upper()
    target_type = str(target_action.get("action", "NOOP")).upper()
    if pred_type == target_type:
        return 1.0, {"target_action_type": target_type, "match": "action_type"}
    return 0.0, {"target_action_type": target_type, "match": "none"}


def _transition_compare(extra_info: dict[str, Any], current_skill: str, candidate_skill: str) -> tuple[float, float, dict[str, Any]]:
    from skill_alpha_env.benchmarks.cl_bench import CLBenchDataset, CLBenchEnv
    from skill_alpha_env.benchmarks.spreadsheet import SpreadsheetBenchDataset, SpreadsheetBenchEnv
    from skill_alpha_env.benchmarks.tau2 import Tau2BenchDataset, Tau2BenchEnv
    from skill_alpha_env.verifiers.transition import compare_transitions

    group_domains = {
        "tau2_airline": "airline",
        "tau2_retail": "retail",
        "tau2_telecom": "telecom",
    }
    settings = get_settings(PROJECT_DIR / ".env")
    group = str(extra_info.get("group") or extra_info.get("group_id") or "")
    worker_model = str(extra_info.get("worker_model") or os.environ.get("SKILL_ALPHA_RL_WORKER_MODEL", ""))
    if not worker_model:
        raise ValueError("SKILL_ALPHA_RL_WORKER_MODEL is required")
    task_id = str(extra_info.get("eval_task_id") or "")
    cache_root = Path(os.environ.get("SKILL_ALPHA_RL_CACHE_ROOT", str(DEFAULT_CACHE_ROOT)))
    runtime_key = str(extra_info.get("reward_cache_key") or extra_info.get("sample_id") or task_id or "unknown")
    run_root = Path(extra_info.get("reward_run_root") or cache_root / "transition_runtime" / _safe_path_name(runtime_key))
    max_tokens = int(extra_info.get("transition_max_tokens") or os.environ.get("SKILL_ALPHA_TRANSITION_MAX_TOKENS", "512"))
    score_margin = float(extra_info.get("score_margin", 0.01))
    judge_model = str(
        extra_info.get("judge_model")
        or os.environ.get("TRANSITION_VERIFIER_MODEL")
        or os.environ.get("CL_BENCH_JUDGE_MODEL")
        or "gpt-5.4"
    )
    os.environ["TRANSITION_VERIFIER_MODEL"] = judge_model
    settings = get_settings(PROJECT_DIR / ".env")
    worker = WorkerClient(settings=_worker_settings(settings), model=worker_model, timeout_sec=180)

    if group == "cl_bench":
        dataset = CLBenchDataset(settings.cl_bench_path)
        task = extra_info.get("cl_task")
        if isinstance(task, dict):
            task_id = str(task.get("task_id") or task_id)
        if not task_id:
            raise ValueError("cl_bench transition reward requires extra_info.cl_task or extra_info.eval_task_id")
        env = CLBenchEnv(dataset, worker)
        env.reset(task_id)
    elif group == "spreadsheetbench":
        dataset = SpreadsheetBenchDataset(settings.spreadsheet_bench_tar)
        if not task_id:
            raise ValueError("spreadsheet transition reward requires extra_info.eval_task_id")
        env = SpreadsheetBenchEnv(dataset, worker, run_root / "spreadsheetbench")
        env.reset(task_id)
    elif group in group_domains:
        domain = group_domains[group]
        split = str(extra_info.get("split") or extra_info.get("eval_split") or "test")
        dataset = Tau2BenchDataset(settings.tau2_domains_dir)
        if not task_id:
            raise ValueError("tau2 transition reward requires extra_info.eval_task_id")
        env = Tau2BenchEnv(dataset, worker, run_root / "tau2_bench")
        env.reset(f"{domain}:{split}:{task_id}")
    else:
        raise ValueError(f"unsupported transition group for reward compare: {group}")

    case = env.capture_transition_case(
        label=str(extra_info.get("transition_label") or "reward"),
        failure_signal=extra_info.get("failure_signal") if isinstance(extra_info.get("failure_signal"), dict) else None,
    )
    old = env.rollout_one_step(case, skill_text=current_skill, skill_label="current", max_tokens=max_tokens)
    new = env.rollout_one_step(case, skill_text=candidate_skill, skill_label="candidate", max_tokens=max_tokens)
    comparison = compare_transitions(case, old, new, settings=settings, score_margin=score_margin)
    return (
        float(comparison.old_score),
        float(comparison.new_score),
        {
            "protocol": "transition_compare",
            "case": {
                "case_id": case.case_id,
                "benchmark": case.benchmark,
                "task_id": case.task_id,
                "task_metadata": case.task_metadata,
            },
            "old": {
                "output": old.output[:4000],
                "env_metrics": old.env_metrics,
                "metadata": old.metadata,
            },
            "new": {
                "output": new.output[:4000],
                "env_metrics": new.env_metrics,
                "metadata": new.metadata,
            },
            "comparison": {
                "binary_reward": comparison.binary_reward,
                "preference": comparison.preference,
                "decision_source": comparison.decision_source,
                "old_score": comparison.old_score,
                "new_score": comparison.new_score,
                "rubric_scores": comparison.rubric_scores,
                "env_old": comparison.env_old,
                "env_new": comparison.env_new,
                "judge": comparison.judge,
                "gates": comparison.gates,
                "reason": comparison.reason,
            },
        },
    )


def _run_with_process_timeout(func: Any, args: tuple[Any, ...], timeout_sec: int, task_id: str) -> dict[str, Any]:
    """Run a single expensive benchmark task in a killable child process.

    ThreadPoolExecutor timeouts cannot stop a worker that is blocked inside a
    benchmark runner or a shell subprocess. A short-lived child process gives the
    RL reward path a hard boundary: if the task exceeds the budget, kill the
    whole child process group and return a normal failed evaluation row.
    """
    if timeout_sec <= 0:
        return func(*args)

    ctx = mp.get_context("fork")
    result_queue = ctx.Queue(maxsize=1)

    def target() -> None:
        try:
            os.setsid()
        except Exception:
            pass
        try:
            result_queue.put(("ok", func(*args)))
        except BaseException as exc:  # noqa: BLE001 - child must report all failures.
            result_queue.put(("err", f"{type(exc).__name__}: {exc}", traceback.format_exc()[-4000:]))

    proc = ctx.Process(target=target, name=f"skill-alpha-eval-{task_id}")
    proc.start()
    proc.join(timeout_sec)
    if proc.is_alive():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.join(10)
        return {
            "task_id": task_id,
            "score": 0.0,
            "ok": False,
            "feedback": f"evaluation_task_timeout_after_{timeout_sec}s",
            "timeout_sec": timeout_sec,
        }
    try:
        status, payload, *rest = result_queue.get_nowait()
    except queue.Empty:
        return {
            "task_id": task_id,
            "score": 0.0,
            "ok": False,
            "feedback": f"evaluation_child_exited_without_result code={proc.exitcode}",
            "timeout_sec": timeout_sec,
        }
    if status == "ok":
        return payload
    return {
        "task_id": task_id,
        "score": 0.0,
        "ok": False,
        "feedback": f"evaluation_error: {payload}",
        "traceback_tail": rest[0] if rest else "",
    }


def _mean_score(rows: list[dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    scores: list[float] = []
    ok_count = 0
    failures: list[dict[str, Any]] = []
    for row in rows:
        score = row.get("score")
        if isinstance(score, (int, float, bool)):
            value = float(score)
        else:
            value = 1.0 if row.get("ok") else 0.0
        scores.append(value)
        if bool(row.get("ok")):
            ok_count += 1
        elif len(failures) < 5:
            failures.append(
                {
                    "task_id": row.get("task_id"),
                    "score": row.get("score"),
                    "feedback": row.get("feedback"),
                    "raw_eval_ref": row.get("raw_eval_ref"),
                }
            )
    mean = sum(scores) / len(scores) if scores else 0.0
    return mean, {"count": len(rows), "ok": ok_count, "failures": failures}


def _full_eval_cache_key(group: str, worker_model: str, skill_text: str, task_limit: int, seed: int, task_selection: str = "default") -> str:
    return _stable_hash(
        {
            "protocol": "experience_full_eval_v1",
            "group": group,
            "worker_model": worker_model,
            "skill_sha256": hashlib.sha256(skill_text.encode("utf-8")).hexdigest(),
            "task_limit": task_limit,
            "seed": seed,
            "task_selection": task_selection,
            "spreadsheet_task_ids": os.environ.get("SKILL_ALPHA_SPREADSHEET_TASK_IDS", ""),
            "spreadsheet_short_pool": os.environ.get("SKILL_ALPHA_SPREADSHEET_SHORT_POOL", ""),
            "spreadsheet_fast_task_ids": os.environ.get("SKILL_ALPHA_SPREADSHEET_FAST_TASK_IDS", ""),
        }
    )


def _run_experience_full_eval(
    *,
    extra_info: dict[str, Any],
    skill_text: str,
    skill_label: str,
    cache_root: Path,
) -> dict[str, Any]:
    """Evaluate a skill with full benchmark rollouts on a fixed test subset.

    This is intentionally separate from transition_compare. SpreadsheetBench
    and tau2-bench are multi-step tasks, so their RL reward should observe the
    final task score instead of a single local step whenever the edit passes
    deterministic quality gates.
    """
    from evaluation.experience import (
        GROUP_DOMAINS,
        eval_spreadsheet_task,
        eval_tau2_task,
        get_spreadsheet_tasks,
        get_tau2_tasks,
        safe_name,
    )

    settings = get_settings(PROJECT_DIR / ".env")
    group = str(extra_info.get("group") or extra_info.get("group_id") or "")
    worker_model = str(extra_info.get("worker_model") or os.environ.get("SKILL_ALPHA_RL_WORKER_MODEL", ""))
    if not worker_model:
        raise ValueError("SKILL_ALPHA_RL_WORKER_MODEL is required")
    explicit_task_limit = extra_info.get("full_eval_task_limit") or os.environ.get("SKILL_ALPHA_RL_EXPERIENCE_TEST_TASKS")
    if explicit_task_limit not in (None, ""):
        task_limit = int(explicit_task_limit)
    else:
        task_limit = 20 if group == "spreadsheetbench" else 0
    workers = int(os.environ.get("SKILL_ALPHA_RL_EXPERIENCE_EVAL_WORKERS", os.environ.get("RL_REWARD_WORKERS", "8")))
    full_eval_timeout_sec = int(os.environ.get("SKILL_ALPHA_RL_FULL_EVAL_TIMEOUT_SEC", "900"))
    spreadsheet_max_turns = int(os.environ.get("SPREADSHEET_MAX_TURNS", "50"))
    tau2_max_steps = int(os.environ.get("TAU2_MAX_STEPS", "50"))
    seed = int(extra_info.get("full_eval_seed") or os.environ.get("SKILL_ALPHA_RL_EXPERIENCE_EVAL_SEED", "42"))
    task_selection = str(
        extra_info.get("full_eval_task_selection")
        or os.environ.get("SKILL_ALPHA_SPREADSHEET_TASK_SELECTION")
        or ("first" if group == "spreadsheetbench" else "default")
    )
    run_key = _full_eval_cache_key(group, worker_model, skill_text, task_limit, seed, task_selection)
    eval_root = cache_root / "full_eval_runtime" / group / safe_name(worker_model) / run_key
    result_path = cache_root / "full_eval_cache" / group / safe_name(worker_model) / f"{run_key}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    if group == "spreadsheetbench":
        tasks = get_spreadsheet_tasks(settings, task_limit, task_selection)

        def run_one(task: Any) -> dict[str, Any]:
            task_id = str(getattr(task, "task_id", getattr(task, "id", "unknown")))
            per_task_timeout_sec = int(os.environ.get("SKILL_ALPHA_RL_EVAL_TASK_TIMEOUT_SEC", "300"))
            return _run_with_process_timeout(
                eval_spreadsheet_task,
                (
                    settings,
                    task,
                    "skill_alpha_rl",
                    group,
                    worker_model,
                    skill_text,
                    f"cache://{run_key}/{skill_label}",
                    eval_root,
                    spreadsheet_max_turns,
                    "policy",
                ),
                per_task_timeout_sec,
                task_id,
            )

    elif group in GROUP_DOMAINS:
        domain = GROUP_DOMAINS[group]
        tasks = get_tau2_tasks(settings, domain, task_limit)

        def run_one(task: Any) -> dict[str, Any]:
            task_id = str(getattr(task, "task_id", getattr(task, "id", "unknown")))
            per_task_timeout_sec = int(os.environ.get("SKILL_ALPHA_RL_EVAL_TASK_TIMEOUT_SEC", "300"))
            return _run_with_process_timeout(
                eval_tau2_task,
                (
                    settings,
                    domain,
                    task,
                    "skill_alpha_rl",
                    group,
                    worker_model,
                    skill_text,
                    f"cache://{run_key}/{skill_label}",
                    eval_root,
                    tau2_max_steps,
                    seed,
                    "policy",
                ),
                per_task_timeout_sec,
                task_id,
            )

    else:
        raise ValueError(f"unsupported full experience group: {group}")

    rows: list[dict[str, Any]] = []
    timed_out_tasks: list[str] = []
    started = time.time()
    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    futures = {pool.submit(run_one, task): task for task in tasks}
    pending = set(futures)
    try:
        try:
            iterator = as_completed(futures, timeout=full_eval_timeout_sec if full_eval_timeout_sec > 0 else None)
            for future in iterator:
                pending.discard(future)
                task = futures[future]
                task_id = str(getattr(task, "task_id", getattr(task, "id", "unknown")))
                try:
                    rows.append(future.result())
                except Exception as exc:
                    rows.append(
                        {
                            "task_id": task_id,
                            "score": 0.0,
                            "ok": False,
                            "feedback": f"evaluation_error: {type(exc).__name__}: {exc}",
                        }
                    )
        except FuturesTimeoutError:
            for future in list(pending):
                task = futures[future]
                task_id = str(getattr(task, "task_id", getattr(task, "id", "unknown")))
                timed_out_tasks.append(task_id)
                future.cancel()
                rows.append(
                    {
                        "task_id": task_id,
                        "score": 0.0,
                        "ok": False,
                        "feedback": f"evaluation_timeout_after_{full_eval_timeout_sec}s",
                    }
                )
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    mean, summary = _mean_score(rows)
    payload = {
        "protocol": "experience_full_eval_v1",
        "group": group,
        "worker_model": worker_model,
        "skill_label": skill_label,
        "skill_chars": len(skill_text),
        "task_limit": task_limit,
        "workers": workers,
        "full_eval_timeout_sec": full_eval_timeout_sec,
        "timed_out_tasks": timed_out_tasks,
        "seed": seed,
        "task_selection": task_selection if group == "spreadsheetbench" else "default",
        "task_ids": [str(row.get("task_id", "")) for row in rows],
        "score": mean,
        "summary": summary,
        "rows": rows,
        "run_root": str(eval_root),
        "latency_sec": time.time() - started,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _experience_full_compare(extra_info: dict[str, Any], current_skill: str, candidate_skill: str, cache_root: Path) -> tuple[float, float, dict[str, Any]]:
    old = _run_experience_full_eval(
        extra_info=extra_info,
        skill_text=current_skill,
        skill_label="current",
        cache_root=cache_root,
    )
    new = _run_experience_full_eval(
        extra_info=extra_info,
        skill_text=candidate_skill,
        skill_label="candidate",
        cache_root=cache_root,
    )
    return (
        float(old.get("score", 0.0)),
        float(new.get("score", 0.0)),
        {
            "protocol": "experience_full_task_compare",
            "old": old,
            "new": new,
            "score_margin": float(extra_info.get("score_margin", 0.01)),
        },
    )


def _query_full_eval_cache_key(
    *,
    group: str,
    split: str,
    task_id: str,
    worker_model: str,
    skill_text: str,
    max_turns_or_steps: int,
    seed: int,
) -> str:
    return _stable_hash(
        {
            "protocol": "experience_query_full_eval_v1",
            "group": group,
            "split": split,
            "task_id": task_id,
            "worker_model": worker_model,
            "skill_sha256": hashlib.sha256(skill_text.encode("utf-8")).hexdigest(),
            "max_turns_or_steps": max_turns_or_steps,
            "seed": seed,
        }
    )


def _score_eval_row(row: dict[str, Any]) -> float:
    score = row.get("score")
    if isinstance(score, (int, float, bool)):
        return float(score)
    return 1.0 if row.get("ok") else 0.0


def _run_experience_query_full_eval(
    *,
    extra_info: dict[str, Any],
    skill_text: str,
    skill_label: str,
    cache_root: Path,
) -> dict[str, Any]:
    """Run exactly the eval query bound to this RL sample to completion.

    This is query-local full-task reward, not a broad 20-test benchmark and not
    a one-step transition. It uses the sample's eval_task_id/split as the anchor.
    """
    from evaluation.experience import (
        GROUP_DOMAINS,
        eval_spreadsheet_task,
        eval_tau2_task,
        safe_name,
    )

    settings = get_settings(PROJECT_DIR / ".env")
    group = str(extra_info.get("group") or extra_info.get("group_id") or "")
    eval_ref = extra_info.get("eval_query_ref") if isinstance(extra_info.get("eval_query_ref"), dict) else {}
    task_id = str(extra_info.get("eval_task_id") or eval_ref.get("task_id") or "")
    split = str(extra_info.get("eval_split") or eval_ref.get("split") or extra_info.get("split") or "train")
    worker_model = str(extra_info.get("worker_model") or os.environ.get("SKILL_ALPHA_RL_WORKER_MODEL", ""))
    if not worker_model:
        raise ValueError("SKILL_ALPHA_RL_WORKER_MODEL is required")
    seed = int(extra_info.get("full_eval_seed") or os.environ.get("SKILL_ALPHA_RL_EXPERIENCE_EVAL_SEED", "42"))
    spreadsheet_max_turns = int(os.environ.get("SPREADSHEET_MAX_TURNS", "50"))
    tau2_max_steps = int(os.environ.get("TAU2_MAX_STEPS", "50"))
    timeout_sec = int(os.environ.get("SKILL_ALPHA_RL_EVAL_TASK_TIMEOUT_SEC", "300"))

    if not task_id:
        raise ValueError("experience query full reward requires eval_task_id")
    if group not in {"spreadsheetbench", *GROUP_DOMAINS.keys()}:
        raise ValueError(f"unsupported query full experience group: {group}")

    max_turns_or_steps = spreadsheet_max_turns if group == "spreadsheetbench" else tau2_max_steps
    run_key = _query_full_eval_cache_key(
        group=group,
        split=split,
        task_id=task_id,
        worker_model=worker_model,
        skill_text=skill_text,
        max_turns_or_steps=max_turns_or_steps,
        seed=seed,
    )
    result_path = cache_root / "query_full_eval_cache" / group / safe_name(worker_model) / f"{run_key}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    run_root = cache_root / "query_full_eval_runtime" / group / safe_name(worker_model) / run_key / skill_label
    started = time.time()
    if group == "spreadsheetbench":
        from skill_alpha_env.benchmarks.spreadsheet import SpreadsheetBenchDataset

        dataset = SpreadsheetBenchDataset(settings.spreadsheet_bench_tar)
        try:
            task = dataset.by_task_id[task_id]
        except KeyError as exc:
            raise ValueError(f"spreadsheet eval_task_id not found: {task_id}") from exc
        row = _run_with_process_timeout(
            eval_spreadsheet_task,
            (
                settings,
                task,
                "skill_alpha_rl",
                group,
                worker_model,
                skill_text,
                f"cache://{run_key}/{skill_label}",
                run_root,
                spreadsheet_max_turns,
                "policy",
            ),
            timeout_sec,
            task_id,
        )
    else:
        from evaluation.experience import ensure_tau2

        ensure_tau2(settings)
        from tau2.runner import get_tasks

        domain = GROUP_DOMAINS[group]
        tasks = get_tasks(domain, task_split_name=split)
        task_by_id = {str(getattr(task, "id", "")): task for task in tasks}
        task = task_by_id.get(task_id)
        if task is None:
            raise ValueError(f"tau2 eval_task_id not found: {domain}:{split}:{task_id}")
        row = _run_with_process_timeout(
            eval_tau2_task,
            (
                settings,
                domain,
                task,
                "skill_alpha_rl",
                group,
                worker_model,
                skill_text,
                f"cache://{run_key}/{skill_label}",
                run_root,
                tau2_max_steps,
                seed,
                "policy",
            ),
            timeout_sec,
            task_id,
        )

    payload = {
        "protocol": "experience_query_full_eval_v1",
        "group": group,
        "split": split,
        "task_id": task_id,
        "worker_model": worker_model,
        "skill_label": skill_label,
        "skill_chars": len(skill_text),
        "max_turns_or_steps": max_turns_or_steps,
        "timeout_sec": timeout_sec,
        "score": _score_eval_row(row),
        "ok": bool(row.get("ok")),
        "row": row,
        "run_root": str(run_root),
        "latency_sec": time.time() - started,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _experience_query_local_compare(extra_info: dict[str, Any], current_skill: str, candidate_skill: str) -> tuple[float, float, dict[str, Any]]:
    """Compare current vs candidate skill on the query-local full task.

    The edit is rewarded by its effect on the attached downstream query.
    SpreadsheetBench and tau2 are multi-step tasks, so the query is run to
    completion for both current and candidate skill.
    """
    cache_root = Path(os.environ.get("SKILL_ALPHA_RL_CACHE_ROOT", str(DEFAULT_CACHE_ROOT)))
    old = _run_experience_query_full_eval(
        extra_info=extra_info,
        skill_text=current_skill,
        skill_label="current",
        cache_root=cache_root,
    )
    new = _run_experience_query_full_eval(
        extra_info=extra_info,
        skill_text=candidate_skill,
        skill_label="candidate",
        cache_root=cache_root,
    )
    return (
        float(old.get("score", 0.0)),
        float(new.get("score", 0.0)),
        {
            "protocol": "experience_query_local_full_task_compare",
            "old": old,
            "new": new,
            "eval_query_ref": extra_info.get("eval_query_ref") or {
                "benchmark": extra_info.get("group") or extra_info.get("group_id"),
                "task_id": extra_info.get("eval_task_id"),
                "split": extra_info.get("eval_split") or extra_info.get("split"),
            },
            "score_margin": float(extra_info.get("score_margin", 0.01)),
        },
    )


def score_skill_alpha_action(
    *,
    solution_str: str,
    ground_truth: dict[str, Any] | None,
    extra_info: dict[str, Any] | None,
    cache_root: str | Path | None = None,
) -> RewardResult:
    extra_info = jsonable(dict(extra_info or {}))
    ground_truth = jsonable(dict(ground_truth or {}))
    current_skill = str(extra_info.get("current_skill") or ground_truth.get("current_skill") or "")
    sample_id = str(extra_info.get("sample_id") or extra_info.get("example_id") or extra_info.get("index") or "unknown")
    reward_mode = str(extra_info.get("reward_mode") or os.environ.get("SKILL_ALPHA_RL_REWARD_MODE", "target_action"))
    cache_root = Path(cache_root or os.environ.get("SKILL_ALPHA_RL_CACHE_ROOT") or DEFAULT_CACHE_ROOT)
    cache_key = _stable_hash(
        {
            "sample_id": sample_id,
            "solution": solution_str,
            "mode": reward_mode,
            "protocol": (
                "cl_bench_transition_compare_quality_v2_strict_group_noop"
                if reward_mode == "cl_bench_compare"
                else "experience_query_local_full_task_compare_quality_v2_strict_group_noop"
                if reward_mode == "experience_compare"
                else "target_action_quality_v2_strict_group_noop"
            ),
            "rl_dataset_version": extra_info.get("rl_dataset_version"),
            "eval_query_ref": extra_info.get("eval_query_ref"),
            "worker": extra_info.get("worker_model"),
        }
    )
    path = _cache_path(cache_root, cache_key)
    cached = _read_cache(path)
    if cached is not None:
        cached.extra.setdefault("cache_hit", True)
        return cached

    extra_info["reward_cache_key"] = cache_key
    started = time.time()
    try:
        think, action, parse_errors = parse_skill_manager_output_strict(solution_str)
        blocking_parse_errors = [error for error in parse_errors if error != "empty_think"]
        action_valid = not blocking_parse_errors and validate_action_schema(action)
        action_type = str(action.get("action", "NOOP")).upper()
        if not action_valid:
            result = RewardResult(
                score=0.0,
                action_type=action_type,
                action_valid=False,
                decision_source="invalid_action_schema",
                current_skill_chars=len(current_skill),
                candidate_skill_chars=len(current_skill),
                reward_error="malformed_action",
                extra={
                    "parsed_action": action,
                    "parse_errors": parse_errors,
                    "think_chars": len(think),
                },
            )
            _write_cache(path, result)
            return result

        if action_type == "NOOP" and not current_skill.strip():
            result = RewardResult(
                score=0.0,
                action_type=action_type,
                action_valid=True,
                decision_source="empty_skill_noop_hard_penalty",
                current_skill_chars=0,
                candidate_skill_chars=0,
                old_score=0.0,
                new_score=0.0,
                reward_error="empty_skill_noop_hard_penalty",
                extra={"parsed_action": action, "think_chars": len(think), "latency_sec": time.time() - started},
            )
            _write_cache(path, result)
            return result

        candidate_skill = apply_action(current_skill, action)
        quality_report = check_skill_edit_quality(
            current_skill=current_skill,
            action=action,
            candidate_skill=candidate_skill,
            max_skill_chars=int(extra_info.get("max_skill_chars") or os.environ.get("SKILL_ALPHA_MAX_SKILL_CHARS", "24000")),
        )
        if quality_report.hard_failed:
            result = RewardResult(
                score=0.0,
                action_type=action_type,
                action_valid=True,
                decision_source="skill_quality_hard_fail",
                current_skill_chars=len(current_skill),
                candidate_skill_chars=len(candidate_skill),
                old_score=0.0,
                new_score=0.0,
                reward_error="skill_quality_hard_fail",
                extra={
                    "quality_report": quality_report.to_dict(),
                    "parsed_action": action,
                    "think_chars": len(think),
                    "latency_sec": time.time() - started,
                },
            )
            _write_cache(path, result)
            return result

        if action_type == "NOOP":
            result = RewardResult(
                score=0.0,
                action_type="NOOP",
                action_valid=True,
                decision_source="noop_pending_group_comparison",
                current_skill_chars=len(current_skill),
                candidate_skill_chars=len(candidate_skill),
                old_score=0.0,
                new_score=0.0,
                extra={
                    "parsed_action": action,
                    "parse_errors": parse_errors,
                    "think_chars": len(think),
                    "quality_report": quality_report.to_dict(),
                    "latency_sec": time.time() - started,
                },
            )
            _write_cache(path, result)
            return result

        if reward_mode == "target_action":
            score, detail = _target_action_reward(action, _get_target_action(extra_info, ground_truth))
            result = RewardResult(
                score=score,
                action_type=action_type,
                action_valid=True,
                decision_source="target_action_proxy",
                current_skill_chars=len(current_skill),
                candidate_skill_chars=len(candidate_skill),
                old_score=0.0,
                new_score=score,
                extra={"detail": detail, "quality_report": quality_report.to_dict(), "latency_sec": time.time() - started},
            )
        elif reward_mode == "cl_bench_compare":
            if "cl_task" not in extra_info and "cl_task" in ground_truth:
                extra_info["cl_task"] = ground_truth["cl_task"]
            old_score, new_score, detail = _transition_compare(extra_info, current_skill, candidate_skill)
            score = 1.0 if new_score > old_score + float(extra_info.get("score_margin", 0.01)) else 0.0
            result = RewardResult(
                score=score,
                action_type=action_type,
                action_valid=True,
                decision_source="cl_bench_compare",
                current_skill_chars=len(current_skill),
                candidate_skill_chars=len(candidate_skill),
                old_score=old_score,
                new_score=new_score,
                extra={"detail": detail, "quality_report": quality_report.to_dict(), "latency_sec": time.time() - started},
            )
        elif reward_mode == "experience_compare":
            old_score, new_score, detail = _experience_query_local_compare(extra_info, current_skill, candidate_skill)
            score = 1.0 if new_score > old_score + float(extra_info.get("score_margin", 0.01)) else 0.0
            result = RewardResult(
                score=score,
                action_type=action_type,
                action_valid=True,
                decision_source="experience_query_local_full_task_compare",
                current_skill_chars=len(current_skill),
                candidate_skill_chars=len(candidate_skill),
                old_score=old_score,
                new_score=new_score,
                extra={"detail": detail, "quality_report": quality_report.to_dict(), "latency_sec": time.time() - started},
            )
        else:
            raise ValueError(f"unknown reward_mode={reward_mode}")
    except Exception as exc:
        result = RewardResult(
            score=0.0,
            action_type="ERROR",
            action_valid=False,
            decision_source="reward_exception",
            current_skill_chars=len(current_skill),
            candidate_skill_chars=len(current_skill),
            reward_error=f"{type(exc).__name__}: {exc}",
            extra={"latency_sec": time.time() - started},
        )
    _write_cache(path, result)
    return result
