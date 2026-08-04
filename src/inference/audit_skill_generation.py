from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def skill_headings(skill: str) -> list[str]:
    headings: list[str] = []
    in_fence = False
    for line in skill.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if match:
            headings.append(f"{match.group(1)} {match.group(2).strip().casefold()}")
    return headings


def group_for_path(path: Path) -> str:
    parts = path.parts
    if "cl_bench" in parts:
        return "cl_bench"
    if "experience" in parts:
        skill_index = max(i for i, part in enumerate(parts) if part == "skills")
        return parts[skill_index + 2]
    return "unknown"


def summarize_counter(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items(), key=lambda item: (-item[1], item[0])))


def audit(run_root: Path) -> dict[str, Any]:
    action_files = sorted(run_root.rglob("actions.jsonl"))
    skill_files = sorted(run_root.rglob("SKILL.md"))
    actions_by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for path in action_files:
        group = group_for_path(path)
        for row in read_jsonl(path):
            row["_source"] = str(path)
            actions_by_group[group].append(row)

    skill_lengths: dict[str, list[int]] = defaultdict(list)
    skill_counts: Counter[str] = Counter()
    empty_skills: list[str] = []
    duplicate_heading_skills: list[str] = []
    short_skills: list[str] = []
    for path in skill_files:
        group = group_for_path(path)
        skill = path.read_text(encoding="utf-8")
        length = len(skill.strip())
        skill_counts[group] += 1
        skill_lengths[group].append(length)
        if not skill.strip():
            empty_skills.append(str(path))
        if length < 200:
            short_skills.append(str(path))
        headings = skill_headings(skill)
        if len(headings) != len(set(headings)):
            duplicate_heading_skills.append(str(path))

    groups: dict[str, Any] = {}
    for group, rows in sorted(actions_by_group.items()):
        action_types = Counter(str((row.get("action") or {}).get("action", "UNKNOWN")) for row in rows)
        statuses = Counter(str(row.get("quality_status", "missing")) for row in rows)
        attempts = Counter(str(row.get("quality_attempt_count", "missing")) for row in rows)
        failures = [row for row in rows if row.get("generation_failed")]
        empty_think_attempts = 0
        hard_failures: Counter[str] = Counter()
        warnings: Counter[str] = Counter()
        for row in rows:
            for attempt in row.get("attempts") or []:
                if not str(attempt.get("think", "")).strip():
                    empty_think_attempts += 1
                report = attempt.get("quality_report") or {}
                hard_failures.update(str(item) for item in report.get("hard_failures") or [])
                warnings.update(str(item) for item in report.get("warnings") or [])
        lengths = skill_lengths.get(group, [])
        groups[group] = {
            "action_rows": len(rows),
            "skill_count": skill_counts[group],
            "action_distribution": summarize_counter(action_types),
            "quality_status_distribution": summarize_counter(statuses),
            "attempt_count_distribution": summarize_counter(attempts),
            "first_pass_rate": (
                sum(row.get("quality_attempt_count") == 1 for row in rows) / len(rows)
                if rows
                else 0.0
            ),
            "generation_failed_count": len(failures),
            "generation_failed_sources": [row["_source"] for row in failures[:20]],
            "empty_think_attempts": empty_think_attempts,
            "hard_failure_distribution": summarize_counter(hard_failures),
            "warning_distribution": summarize_counter(warnings),
            "skill_length_chars": {
                "min": min(lengths) if lengths else None,
                "median": median(lengths) if lengths else None,
                "mean": mean(lengths) if lengths else None,
                "max": max(lengths) if lengths else None,
            },
        }

    return {
        "run_root": str(run_root),
        "action_file_count": len(action_files),
        "skill_file_count": len(skill_files),
        "groups": groups,
        "global_issues": {
            "empty_skill_count": len(empty_skills),
            "empty_skills": empty_skills[:20],
            "short_skill_under_200_chars_count": len(short_skills),
            "short_skills": short_skills[:20],
            "duplicate_heading_skill_count": len(duplicate_heading_skills),
            "duplicate_heading_skills": duplicate_heading_skills[:20],
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline audit for generated Skill-Alpha skills.")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.run_root)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
