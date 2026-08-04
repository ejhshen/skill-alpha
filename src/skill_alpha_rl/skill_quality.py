from __future__ import annotations

import re
from difflib import SequenceMatcher
from dataclasses import dataclass, field
from typing import Any

from skill_alpha_rl.skill_actions import (
    apply_action,
    find_section_span,
    markdown_heading_spans,
    normalize_heading_title,
    remove_section,
)


@dataclass
class SkillQualityReport:
    hard_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def hard_failed(self) -> bool:
        return bool(self.hard_failures)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hard_failed": self.hard_failed,
            "hard_failures": self.hard_failures,
            "warnings": self.warnings,
            "metrics": self.metrics,
        }


def markdown_headings(skill_md: str) -> list[str]:
    return [heading for heading, _, _, _ in markdown_heading_spans(skill_md or "")]


def first_heading(text: str) -> str | None:
    headings = markdown_heading_spans(text or "")
    return headings[0][0] if headings else None


def has_duplicate_heading(skill_md: str) -> bool:
    seen: set[str] = set()
    for heading, level, _, _ in markdown_heading_spans(skill_md or ""):
        # Skill actions operate on document-level sections. Repeated local
        # subheadings such as "### Procedure" under different sections are valid.
        if level > 2:
            continue
        key = heading.strip().lower()
        if key in seen:
            return True
        seen.add(key)
    return False


def near_duplicate_headings(skill_md: str) -> list[tuple[str, str]]:
    headings = [
        heading
        for heading, level, _, _ in markdown_heading_spans(skill_md or "")
        if level <= 2
    ]
    normalized: list[tuple[str, list[str]]] = []
    stop_words = {"a", "an", "and", "for", "of", "the", "to", "with"}
    for heading in headings:
        title = re.sub(r"^#{1,6}\s+", "", heading).lower()
        words = [word for word in re.findall(r"[a-z0-9]+", title) if word not in stop_words]
        normalized.append((heading, words))

    pairs: list[tuple[str, str]] = []
    for index, (left_heading, left_words) in enumerate(normalized):
        if len(left_words) < 2:
            continue
        for right_heading, right_words in normalized[index + 1 :]:
            if len(right_words) < 2 or left_heading.lower() == right_heading.lower():
                continue
            left_text = " ".join(left_words)
            right_text = " ".join(right_words)
            shared = set(left_words) & set(right_words)
            overlap = len(shared) / min(len(set(left_words)), len(set(right_words)))
            similar_text = SequenceMatcher(None, left_text, right_text).ratio() >= 0.82
            same_lead = left_words[:2] == right_words[:2] and overlap >= 2 / 3
            if similar_text or same_lead:
                pairs.append((left_heading, right_heading))
    return pairs


def _section_exists(skill_md: str, title: Any) -> bool:
    title = normalize_heading_title(title, default="")
    return bool(title and find_section_span(skill_md, title) is not None)


def _body_repeats_heading(title: str, content: str) -> bool:
    head = first_heading(content)
    if not head:
        return False
    return normalize_heading_title(head).strip().lower() == normalize_heading_title(title).strip().lower()


def check_skill_edit_quality(
    *,
    current_skill: str,
    action: dict[str, Any],
    candidate_skill: str | None = None,
    max_skill_chars: int = 24000,
) -> SkillQualityReport:
    report = SkillQualityReport()
    current_skill = current_skill or ""
    action_type = str(action.get("action", "NOOP")).upper()
    candidate_skill = apply_action(current_skill, action) if candidate_skill is None else (candidate_skill or "")
    report.metrics = {
        "action_type": action_type,
        "current_skill_chars": len(current_skill),
        "candidate_skill_chars": len(candidate_skill),
        "skill_delta_chars": len(candidate_skill) - len(current_skill),
        "candidate_heading_count": len(markdown_headings(candidate_skill)),
    }

    if len(candidate_skill.strip()) == 0 and action_type != "NOOP":
        report.hard_failures.append("empty_skill")
    if len(candidate_skill) > max_skill_chars:
        report.hard_failures.append("oversized_skill")
    if has_duplicate_heading(candidate_skill):
        report.hard_failures.append("duplicate_heading")
    near_duplicates = near_duplicate_headings(candidate_skill)
    if near_duplicates:
        report.warnings.append("near_duplicate_heading")
        report.metrics["near_duplicate_headings"] = [
            {"left": left, "right": right}
            for left, right in near_duplicates[:12]
        ]

    if action_type == "CREATE":
        sections = action.get("sections") if isinstance(action.get("sections"), list) else []
        if not sections:
            report.hard_failures.append("invalid_create_empty_sections")
        for section in sections:
            if not isinstance(section, dict):
                report.hard_failures.append("invalid_create_section")
                continue
            title = normalize_heading_title(section.get("section_title"), default="")
            content = str(section.get("content") or "")
            if not title:
                report.hard_failures.append("invalid_heading")
            if title and _section_exists(current_skill, title):
                report.hard_failures.append("duplicate_create_heading")
            if title and _body_repeats_heading(title, content):
                report.hard_failures.append("body_repeats_heading")
        if sections and len(sections) > 8:
            report.warnings.append("over_fragmented_create")
        if not current_skill.strip() and len(candidate_skill.strip()) < 500:
            report.warnings.append("very_short_create")

    elif action_type == "UPDATE":
        target = normalize_heading_title(action.get("target_title"), default="")
        if not target or not _section_exists(current_skill, target):
            report.hard_failures.append("invalid_update")
        if target and _body_repeats_heading(target, str(action.get("new_content") or "")):
            report.hard_failures.append("body_repeats_heading")
        if target and not _section_exists(current_skill, target) and _section_exists(candidate_skill, target):
            report.hard_failures.append("hidden_create")

    elif action_type == "MERGE":
        sources = [normalize_heading_title(item, default="") for item in (action.get("source_titles") or [])]
        if len([s for s in sources if s]) < 2:
            report.hard_failures.append("invalid_merge")
        for source in sources:
            if not source or not _section_exists(current_skill, source):
                report.hard_failures.append("invalid_merge_source")
                break
        title = normalize_heading_title(action.get("merged_title"), default="")
        if not title:
            report.hard_failures.append("invalid_heading")
        if title and _body_repeats_heading(title, str(action.get("merged_content") or "")):
            report.hard_failures.append("body_repeats_heading")
        if title and not any(_section_exists(current_skill, source) for source in sources):
            report.hard_failures.append("hidden_create")

    elif action_type == "PRUNE":
        target = normalize_heading_title(action.get("target_title"), default="")
        if not target or not _section_exists(current_skill, target):
            report.hard_failures.append("invalid_prune")
        elif len(remove_section(current_skill, target).strip()) == 0:
            report.hard_failures.append("prune_to_empty")

    elif action_type == "NOOP":
        if candidate_skill != current_skill:
            report.hard_failures.append("noop_changed_skill")

    else:
        report.hard_failures.append("unknown_action")

    delta = len(candidate_skill) - len(current_skill)
    ratio_growth = len(current_skill) >= 2000 and len(candidate_skill) > len(current_skill) * 1.6
    if current_skill and (ratio_growth or delta > 8000):
        report.warnings.append("too_long_delta")
    return report
