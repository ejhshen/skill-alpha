from __future__ import annotations

import json
import re
import shutil
import tarfile
import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import openpyxl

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


DATASET_MEMBER = "spreadsheetbench_verified_400/dataset.json"
DATASET_ROOT = "spreadsheetbench_verified_400"


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value)


def _is_answer_workbook(name: str) -> bool:
    lower_name = name.lower()
    return (
        lower_name == "golden.xlsx"
        or lower_name.endswith("_golden.xlsx")
        or lower_name.endswith("_answer.xlsx")
    )


def _safe_replace_dir(src: Path, dst: Path) -> None:
    src = src.resolve()
    dst = dst.resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"snapshot directory does not exist: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _datetime_to_float(dt: datetime.datetime) -> float:
    excel_start_date = datetime.datetime(1899, 12, 30)
    delta = dt - excel_start_date
    return delta.days + delta.seconds / 86400.0


def _transform_value(value: Any) -> Any:
    if isinstance(value, (int, float)):
        return round(float(value), 2)
    if isinstance(value, datetime.time):
        return str(value)[:-3]
    if isinstance(value, datetime.datetime):
        return round(_datetime_to_float(value), 0)
    if isinstance(value, str):
        try:
            return round(float(value), 2)
        except ValueError:
            return value
    return value


def _compare_cell_value(left: Any, right: Any) -> bool:
    left = _transform_value(left)
    right = _transform_value(right)
    if left in ("", None) and right in ("", None):
        return True
    return type(left) is type(right) and left == right


def _col_name_to_num(name: str) -> int:
    num = 0
    for char in name:
        num = num * 26 + (ord(char.upper()) - ord("A") + 1)
    return num


def _col_num_to_name(num: int) -> str:
    name = ""
    while num > 0:
        num, remainder = divmod(num - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _parse_cell_range(cell_range: str) -> tuple[tuple[int, int], tuple[int, int]]:
    start_cell, end_cell = cell_range.split(":")
    start_col, start_row = "", ""
    end_col, end_row = "", ""
    for char in start_cell:
        if char.isdigit():
            start_row += char
        else:
            start_col += char
    for char in end_cell:
        if char.isdigit():
            end_row += char
        else:
            end_col += char
    return (_col_name_to_num(start_col), int(start_row)), (_col_name_to_num(end_col), int(end_row))


def _generate_cell_names(cell_range: str) -> list[str]:
    if ":" not in cell_range:
        return [cell_range]
    (start_col, start_row), (end_col, end_row) = _parse_cell_range(cell_range)
    return [
        f"{_col_num_to_name(col)}{row}"
        for col in range(start_col, end_col + 1)
        for row in range(start_row, end_row + 1)
    ]


@dataclass(frozen=True)
class SpreadsheetTask:
    row: dict[str, Any]

    @property
    def task_id(self) -> str:
        return str(self.row["id"])

    @property
    def instruction(self) -> str:
        return str(self.row["instruction"])

    @property
    def instruction_type(self) -> str:
        return str(self.row.get("instruction_type", "unknown"))

    @property
    def spreadsheet_path(self) -> str:
        return str(self.row["spreadsheet_path"]).strip("/")


class SpreadsheetBenchDataset:
    def __init__(self, tar_path: str | Path) -> None:
        self.tar_path = Path(tar_path)
        self._tasks: list[SpreadsheetTask] | None = None
        self._by_task_id: dict[str, SpreadsheetTask] | None = None

    @property
    def tasks(self) -> list[SpreadsheetTask]:
        if self._tasks is None:
            with tarfile.open(self.tar_path, "r:gz") as archive:
                member = archive.extractfile(DATASET_MEMBER)
                if member is None:
                    raise FileNotFoundError(f"{DATASET_MEMBER} not found in {self.tar_path}")
                rows = json.load(member)
            self._tasks = [SpreadsheetTask(row=row) for row in rows]
        return self._tasks

    @property
    def by_task_id(self) -> dict[str, SpreadsheetTask]:
        if self._by_task_id is None:
            self._by_task_id = {task.task_id: task for task in self.tasks}
        return self._by_task_id

    def runtime_split(self, train_size: int = 200) -> dict[str, list[SpreadsheetTask]]:
        """Deterministic runtime split for SpreadsheetBench Verified 400."""
        def sort_key(task: SpreadsheetTask) -> tuple[int, str]:
            match = re.search(r"(\d+)$", task.task_id)
            return (int(match.group(1)) if match else 10**9, task.task_id)

        ordered = sorted(self.tasks, key=sort_key)
        return {
            "train": ordered[:train_size],
            "test": ordered[train_size:],
        }

    def split_tasks(self, split: str) -> list[SpreadsheetTask]:
        splits = self.runtime_split()
        if split not in splits:
            raise KeyError(f"unknown SpreadsheetBench split: {split}")
        return splits[split]

    def first_task(self) -> SpreadsheetTask:
        if not self.tasks:
            raise ValueError("SpreadsheetBench dataset is empty")
        return min(self.tasks, key=lambda task: len(task.instruction))

    def extract_task_files(self, task: SpreadsheetTask, output_root: str | Path) -> list[Path]:
        output_dir = Path(output_root) / "spreadsheetbench" / _safe_name(task.task_id)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{DATASET_ROOT}/{task.spreadsheet_path}/"
        written: list[Path] = []

        with tarfile.open(self.tar_path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                if _is_answer_workbook(Path(member.name).name):
                    continue
                relative = Path(member.name).relative_to(prefix)
                target = (output_dir / relative).resolve()
                try:
                    target.relative_to(output_dir.resolve())
                except ValueError as exc:
                    raise ValueError(f"unsafe tar member path: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src = archive.extractfile(member)
                if src is None:
                    continue
                with target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                written.append(target)

        if not written:
            raise FileNotFoundError(f"no spreadsheet files found for task {task.task_id}")
        return written

    def extract_golden_file(self, task: SpreadsheetTask, output_root: str | Path) -> Path:
        output_dir = Path(output_root) / "spreadsheetbench" / _safe_name(task.task_id) / ".golden"
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"{DATASET_ROOT}/{task.spreadsheet_path}/"
        with tarfile.open(self.tar_path, "r:gz") as archive:
            for member in archive.getmembers():
                if not member.isfile() or not member.name.startswith(prefix):
                    continue
                name = Path(member.name).name
                if not _is_answer_workbook(name):
                    continue
                target = output_dir / name
                src = archive.extractfile(member)
                if src is None:
                    continue
                with target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                return target
        raise FileNotFoundError(f"golden workbook not found for task {task.task_id}")


class SpreadsheetBenchEnv:
    benchmark = "spreadsheetbench"

    def __init__(
        self,
        dataset: SpreadsheetBenchDataset,
        worker: WorkerClient,
        artifact_root: str | Path,
    ) -> None:
        self.dataset = dataset
        self.worker = worker
        self.artifact_root = Path(artifact_root)
        self.task: SpreadsheetTask | None = None
        self.files: list[Path] = []
        self.answer: str | None = None
        self.work_dir: Path | None = None
        self.step_index = 0
        self._last_step_checkpoint: CheckpointRef | None = None

    def reset(self, task_id: str) -> Observation:
        self.task = self.dataset.by_task_id[str(task_id)]
        self.files = self.dataset.extract_task_files(self.task, self.artifact_root)
        self.answer = None
        self.work_dir = self.artifact_root / "spreadsheetbench" / _safe_name(self.task.task_id)
        self.step_index = 0
        self._last_step_checkpoint = None
        return self.observe()

    def observe(self) -> Observation:
        if self.task is None:
            raise RuntimeError("environment is not reset")
        file_list = "\n".join(path.name for path in self.files)
        output_file = self._candidate_output_file()
        user_prompt = (
            "Solve exactly one next step for this SpreadsheetBench task using the ReAct bash action protocol below. "
            "The action will be executed in the task working directory, so it must be concrete and safe.\n\n"
            f"Task id: {self.task.task_id}\n"
            f"Instruction type: {self.task.instruction_type}\n"
            f"Instruction: {self.task.instruction}\n"
            f"Required answer position: {self.task.row.get('answer_position', '')}\n"
            f"Required answer sheet: {self.task.row.get('answer_sheet', '')}\n"
            f"Expected output file: {output_file.name}\n"
            f"Available files:\n{file_list}\n\n"
            "Commands run inside the task working directory. Use only the relative file names listed above; never use absolute paths.\n\n"
            "Output exactly:\n"
            "Thought: <brief evidence and next operation>\n\n"
            "Action:\n"
            "{\"name\":\"bash\",\"arguments\":{\"command\":\"YOUR_COMMAND_HERE\"}}\n\n"
            "Rules:\n"
            "- The Action JSON must be a single JSON object and the action name must be bash.\n"
            "- Execute only one concrete next operation or local verification.\n"
            "- Do not access golden/answer files or paths outside the working directory.\n"
            "- Write final answers to the expected output file when the step is ready to modify the workbook.\n"
            "- If the expected output file has already been correctly created, output exactly: ACTION: TASK_COMPLETE"
        )
        if self.answer:
            user_prompt += (
                "\n\nPrevious assistant step:\n"
                f"{self.answer}\n\n"
                "Continue with the next useful step. If the task is already solved, say so and summarize the final answer."
            )
        return Observation(
            messages=[
                {
                    "role": "system",
                    "content": "You are a careful spreadsheet automation agent.",
                },
                {"role": "user", "content": user_prompt},
            ],
            metadata={
                "benchmark": self.benchmark,
                "source_kind": "experience",
                "task_id": self.task.task_id,
                "instruction_type": self.task.instruction_type,
                "work_dir": str(self.work_dir) if self.work_dir else None,
                "files": [str(path) for path in self.files],
                "raw_task": self.task.row,
            },
        )

    def _candidate_output_file(self) -> Path:
        if not self.files:
            raise RuntimeError("environment is not reset")
        for path in self.files:
            if path.name.endswith("_init.xlsx"):
                return path.with_name(path.name.replace("_init.xlsx", "_output.xlsx"))
        for path in self.files:
            if path.suffix.lower() == ".xlsx":
                return path.with_name(path.stem + "_output.xlsx")
        return self.work_dir / "output.xlsx" if self.work_dir else Path("output.xlsx")

    def checkpoint(self, label: str = "static") -> CheckpointRef:
        if self.task is None or self.work_dir is None:
            raise RuntimeError("environment is not reset")
        safe_task_id = _safe_name(self.task.task_id)
        safe_label = _safe_name(label)
        snapshot_dir = (
            self.artifact_root
            / "checkpoints"
            / self.benchmark
            / safe_task_id
            / safe_label
        )
        if snapshot_dir.exists():
            shutil.rmtree(snapshot_dir)
        shutil.copytree(self.work_dir, snapshot_dir)
        return CheckpointRef(
            benchmark=self.benchmark,
            task_id=self.task.task_id,
            state={
                "label": label,
                "snapshot_dir": str(snapshot_dir),
                "work_dir": str(self.work_dir),
                "answer": self.answer,
                "step_index": self.step_index,
            },
        )

    def rollback(self, checkpoint: CheckpointRef) -> Observation:
        if checkpoint.benchmark != self.benchmark:
            raise ValueError(f"wrong checkpoint benchmark: {checkpoint.benchmark}")
        self.task = self.dataset.by_task_id[str(checkpoint.task_id)]
        self.work_dir = Path(checkpoint.state["work_dir"])
        _safe_replace_dir(Path(checkpoint.state["snapshot_dir"]), self.work_dir)
        self.files = sorted(path for path in self.work_dir.rglob("*") if path.is_file())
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
            task_metadata={
                "instruction": self.task.instruction,
                "instruction_type": self.task.instruction_type,
                "answer_position": self.task.row.get("answer_position"),
                "answer_sheet": self.task.row.get("answer_sheet", ""),
            },
            verifier_context={
                "work_dir": str(self.work_dir) if self.work_dir else None,
                "files": [str(path) for path in self.files],
                "note": "Worker cannot see golden files; verifier may use environment metrics from deterministic checks.",
            },
            failure_signal=failure_signal,
        )

    def rollout_one_step(
        self,
        case: TransitionCase,
        *,
        skill_text: str = "",
        skill_label: str = "candidate",
        max_tokens: int = 384,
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
                    "content": f"Additional skill guidance for this single step:\n\n{skill_text}",
                },
            )
        result = self.worker.chat(messages, max_tokens=max_tokens, temperature=temperature)
        self.answer = result.content
        action_metadata: dict[str, Any] = {
            "action_parse_success": False,
            "action_execution_success": False,
            "action_is_complete": False,
            "invalid_action": False,
        }
        execution_success = False
        workbook_valid = True
        local_progress = 0.0
        error_type: str | None = None
        if self.work_dir is not None:
            try:
                from skill_alpha_env.benchmarks.spreadsheet_runtime import _execute_action, _parse_react_response

                thought, action, is_complete, parse_error = _parse_react_response(result.content)
                action_metadata.update(
                    {
                        "thought": thought[:4000],
                        "action": action,
                        "action_is_complete": bool(is_complete),
                    }
                )
                if parse_error:
                    error_type = "parse_error"
                    action_metadata.update({"invalid_action": True, "parse_error": parse_error})
                elif is_complete:
                    eval_result = self.evaluate()
                    execution_success = bool(eval_result.passed)
                    local_progress = float(eval_result.score)
                    action_metadata.update(
                        {
                            "action_parse_success": True,
                            "action_execution_success": execution_success,
                            "task_complete_eval": eval_result.metrics,
                        }
                    )
                    if not execution_success:
                        error_type = "task_complete_without_passing_eval"
                else:
                    exec_result = _execute_action(action, self.work_dir)
                    execution_success = bool(exec_result.success)
                    local_progress = 0.5 if execution_success else 0.0
                    action_metadata.update(
                        {
                            "action_parse_success": True,
                            "action_execution_success": execution_success,
                            "stdout": exec_result.stdout[-4000:],
                            "stderr": exec_result.stderr[-4000:],
                            "return_code": exec_result.return_code,
                            "timed_out": exec_result.timed_out,
                        }
                    )
                    if not execution_success:
                        error_type = "timeout" if exec_result.timed_out else "execution_error"
                        action_metadata["invalid_action"] = True
            except Exception as exc:
                workbook_valid = False
                error_type = "execution_exception"
                action_metadata.update({"invalid_action": True, "exception": f"{type(exc).__name__}: {exc}"})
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
                "workbook_valid": workbook_valid,
                "local_progress": local_progress,
                "side_effect_safety": 1.0 if workbook_valid and not action_metadata["invalid_action"] else 0.0,
                **({"error_type": error_type} if error_type else {}),
            },
            metadata={
                "model": result.model,
                "latency_sec": result.latency_sec,
                "benchmark": self.benchmark,
                "work_dir": str(self.work_dir) if self.work_dir else None,
                "action": action_metadata,
            },
        )

    def step(self, *, max_tokens: int = 384, temperature: float = 0.0) -> StepResult:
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
        if self.task is None or self.work_dir is None:
            raise RuntimeError("environment is not reset")
        answer_position = str(self.task.row.get("answer_position", ""))
        if not answer_position:
            return EvalResult(
                passed=False,
                score=0.0,
                metrics={"error": "missing answer_position"},
                verifier_message="SpreadsheetBench task has no answer_position.",
            )
        try:
            golden_file = self.dataset.extract_golden_file(self.task, self.artifact_root)
            candidates = sorted(self.work_dir.glob("*_output.xlsx")) or sorted(self.work_dir.glob("*_init.xlsx")) or sorted(self.work_dir.glob("*.xlsx"))
            if not candidates:
                raise FileNotFoundError(f"no candidate workbook in {self.work_dir}")
            proc_file = candidates[0]
            wb_gt = openpyxl.load_workbook(filename=golden_file, data_only=True)
            wb_proc = openpyxl.load_workbook(filename=proc_file, data_only=True)
            checks: list[dict[str, Any]] = []
            for sheet_cell_range in answer_position.split(","):
                if "!" in sheet_cell_range:
                    sheet_name, cell_range = sheet_cell_range.split("!", 1)
                    sheet_name = sheet_name.strip("'")
                else:
                    sheet_name = str(self.task.row.get("answer_sheet") or wb_gt.sheetnames[0]).strip("'")
                    cell_range = sheet_cell_range.strip("'")
                if sheet_name not in wb_proc:
                    checks.append({"range": sheet_cell_range, "passed": False, "message": f"worksheet not found: {sheet_name}"})
                    continue
                ws_gt = wb_gt[sheet_name]
                ws_proc = wb_proc[sheet_name]
                failed_message = ""
                passed = True
                total = 0
                correct = 0
                for cell_name in _generate_cell_names(cell_range.strip("'")):
                    total += 1
                    gt_value = ws_gt[cell_name].value
                    proc_value = ws_proc[cell_name].value
                    if _compare_cell_value(gt_value, proc_value):
                        correct += 1
                        continue
                    passed = False
                    if not failed_message:
                        failed_message = (
                            f"Value difference at {sheet_name}!{cell_name}: "
                            f"golden={gt_value!r}, candidate={proc_value!r}"
                        )
                checks.append(
                    {
                        "range": f"{sheet_name}!{cell_range}",
                        "passed": passed,
                        "correct_cells": correct,
                        "total_cells": total,
                        "message": failed_message,
                    }
                )
            total_cells = sum(int(item.get("total_cells", 0)) for item in checks)
            correct_cells = sum(int(item.get("correct_cells", 0)) for item in checks)
            passed = bool(checks) and all(bool(item.get("passed")) for item in checks)
            score = correct_cells / total_cells if total_cells else 0.0
            return EvalResult(
                passed=passed,
                score=score,
                metrics={
                    "candidate_file": str(proc_file),
                    "golden_file": str(golden_file),
                    "answer_position": answer_position,
                    "checks": checks,
                    "correct_cells": correct_cells,
                    "total_cells": total_cells,
                },
                verifier_message="SpreadsheetBench workbook comparison passed." if passed else "SpreadsheetBench workbook comparison failed.",
            )
        except Exception as exc:
            return EvalResult(
                passed=False,
                score=0.0,
                metrics={"error": str(exc), "num_files": len(self.files)},
                verifier_message=f"SpreadsheetBench evaluator error: {exc}",
            )
