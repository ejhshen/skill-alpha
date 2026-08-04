from __future__ import annotations

import importlib.util
import json
import os
import re
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skill_alpha_env.benchmarks.spreadsheet import SpreadsheetBenchDataset, SpreadsheetTask

_spreadsheet_root = os.environ.get("SPREADSHEET_ROOT", "").strip()
SPREADSHEET_ROOT = Path(_spreadsheet_root).expanduser() if _spreadsheet_root else Path("/datasets/spreadsheetbench")
EVALUATION_PY = SPREADSHEET_ROOT / "evaluation" / "evaluation.py"
PROMPT_FORMAT_PY = SPREADSHEET_ROOT / "inference" / "prompt_format.py"

REACT_APPENDIX = """

## Interaction Protocol

At each turn, output exactly one ReAct bash action:

Thought: <current evidence and next step>

Action:
{"name":"bash","arguments":{"command":"YOUR_COMMAND_HERE"}}

Rules:
- The action name must be `bash`.
- Put Python execution inside the bash command.
- Do not use markdown fences around the Action JSON.
- Do not access files outside the current working directory.
- Use the spreadsheet and output paths from the official prompt.
- When the required output file is complete, output exactly:
  ACTION: TASK_COMPLETE
"""


@dataclass
class ExecResult:
    success: bool
    stdout: str
    stderr: str
    return_code: int
    timed_out: bool = False


def _load_compare_workbooks():
    spec = importlib.util.spec_from_file_location("spreadsheetbench_official_eval", EVALUATION_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load SpreadsheetBench evaluator: {EVALUATION_PY}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compare_workbooks


def _load_prompt_format() -> str:
    spec = importlib.util.spec_from_file_location("spreadsheetbench_prompt_format", PROMPT_FORMAT_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load SpreadsheetBench prompt format: {PROMPT_FORMAT_PY}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PROMPT_DF_RCT_FORMAT


def _strip_think(response: str) -> str:
    return re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()


def _extract_json_object(text: str, start: int) -> str | None:
    depth = 0
    in_string = False
    escape = False
    obj_start: int | None = None
    for index in range(start, len(text)):
        char = text[index]
        if obj_start is None:
            if char == "{":
                obj_start = index
                depth = 1
            continue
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


def _parse_react_response(response: str) -> tuple[str, str, bool, str | None]:
    response = _strip_think(response)
    if "ACTION: TASK_COMPLETE" in response:
        return response.strip(), "", True, None
    thought = response.split("Action:", 1)[0].strip()
    action_pos = response.find("Action:")
    if action_pos < 0:
        return thought, "", False, "missing Action: JSON block"
    raw_json = _extract_json_object(response, action_pos + len("Action:"))
    if raw_json is None:
        return thought, "", False, "missing JSON object after Action:"
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return thought, "", False, f"invalid Action JSON: {exc}"
    if payload.get("name") != "bash":
        return thought, "", False, "Action JSON name must be bash"
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict) or not isinstance(arguments.get("command"), str):
        return thought, "", False, "Action JSON must include arguments.command"
    return thought, arguments["command"], False, None


def _safe_action(action: str) -> tuple[bool, str]:
    lowered = action.lower()
    if "golden" in lowered or "_answer.xlsx" in lowered:
        return False, "blocked reference to golden/answer file"
    if re.search(r"(^|[;&|()\s])find\s+/([\s;&|)]|$)", action):
        return False, "blocked full-filesystem scan"
    for token in ("/data/", "/root/", "/home/", "../"):
        if token in action:
            return False, f"blocked path reference: {token}"
    return True, ""


def _execute_action(action: str, work_dir: Path, timeout_sec: int | None = None) -> ExecResult:
    timeout_sec = timeout_sec or int(os.environ.get("SPREADSHEET_ACTION_TIMEOUT_SEC", "120"))
    ok, reason = _safe_action(action)
    if not ok:
        return ExecResult(False, "", reason, -1)
    proc = subprocess.Popen(
        ["bash", "-lc", action],
        cwd=work_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env={**os.environ, "HOME": str(work_dir)},
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_sec)
        return ExecResult(proc.returncode == 0, stdout[-12000:], stderr[-12000:], proc.returncode)
    except subprocess.TimeoutExpired as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = proc.communicate()
        return ExecResult(
            False,
            str(exc.stdout or stdout or "")[-12000:],
            str(exc.stderr or stderr or "")[-12000:],
            -1,
            timed_out=True,
        )


def _official_eval(compare_workbooks, task: SpreadsheetTask, golden_file: Path, output_file: Path) -> dict[str, Any]:
    if not output_file.exists():
        return {
            "ok": False,
            "score": 0.0,
            "feedback": f"missing output file: {output_file.name}",
            "metadata": {"verifier": "spreadsheetbench_official"},
        }
    try:
        passed, message = compare_workbooks(
            str(golden_file),
            str(output_file),
            task.instruction_type,
            str(task.row.get("answer_position", "")),
        )
        return {
            "ok": bool(passed),
            "score": 1.0 if passed else 0.0,
            "feedback": message or ("passed" if passed else "workbook mismatch"),
            "metadata": {
                "verifier": "spreadsheetbench_official",
                "answer_position": task.row.get("answer_position"),
                "answer_sheet": task.row.get("answer_sheet"),
            },
        }
    except Exception as exc:
        return {
            "ok": False,
            "score": 0.0,
            "feedback": f"official evaluator error: {type(exc).__name__}: {exc}",
            "metadata": {"verifier": "spreadsheetbench_official"},
        }


def _task_files(
    dataset: SpreadsheetBenchDataset,
    task: SpreadsheetTask,
    runtime_root: Path,
) -> tuple[Path, Path, Path]:
    files = dataset.extract_task_files(task, runtime_root)
    input_files = sorted(path for path in files if path.name.endswith("_init.xlsx"))
    if not input_files:
        input_files = sorted(path for path in files if path.suffix == ".xlsx")
    if not input_files:
        raise FileNotFoundError(f"no input xlsx for task {task.task_id}")
    input_file = input_files[0]
    output_file = input_file.with_name(input_file.name.replace("_init.xlsx", "_output.xlsx"))
    golden_file = dataset.extract_golden_file(task, runtime_root / "_eval_only")
    return input_file, output_file, golden_file


def _spreadsheet_content(input_file: Path, max_rows: int = 5) -> str:
    import pandas as pd

    excel_file = pd.ExcelFile(input_file)
    chunks: list[str] = []
    for sheet_name in excel_file.sheet_names:
        df = excel_file.parse(sheet_name)
        chunks.extend(
            [
                f"Sheet Name: {sheet_name}",
                df.head(min(max_rows, df.shape[0])).to_string(),
                "-" * 50,
            ]
        )
    return "\n".join(chunks) + "\n"


def _build_official_prompt(
    prompt_format: str,
    task: SpreadsheetTask,
    input_file: Path,
    output_file: Path,
    max_turns: int,
) -> str:
    official_prompt = prompt_format.format_map(
        {
            "instruction": task.instruction,
            "spreadsheet_path": input_file.name,
            "spreadsheet_content": _spreadsheet_content(input_file),
            "instruction_type": task.instruction_type,
            "answer_position": task.row.get("answer_position", ""),
            "max_turn_num": max_turns,
            "output_path": output_file.name,
        }
    )
    return official_prompt + REACT_APPENDIX
