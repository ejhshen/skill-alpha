from __future__ import annotations

import json
import re
from typing import Any


VALID_ACTIONS = {"CREATE", "UPDATE", "MERGE", "PRUNE", "NOOP"}
HEADING_LINE_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")


def normalize_heading_title(title: Any, *, default: str = "## Untitled") -> str:
    """Return a valid Markdown heading, preserving explicit heading depth."""
    text = str(title or "").strip()
    if not text:
        return default
    if re.match(r"^#{1,6}\s+\S", text):
        return text
    text = re.sub(r"^#+\s*", "", text).strip()
    return f"## {text}" if text else default


def markdown_heading_spans(text: str) -> list[tuple[str, int, int, int]]:
    """Return headings outside fenced code blocks as (text, level, start, end)."""
    headings: list[tuple[str, int, int, int]] = []
    fence_char = ""
    fence_len = 0
    offset = 0
    for line in (text or "").splitlines(keepends=True):
        line_text = line.rstrip("\r\n")
        fence_match = FENCE_OPEN_RE.match(line_text)
        if fence_char:
            if fence_match:
                marker = fence_match.group(1)
                suffix = line_text[fence_match.end() :]
                if marker[0] == fence_char and len(marker) >= fence_len and not suffix.strip():
                    fence_char = ""
                    fence_len = 0
            offset += len(line)
            continue
        if fence_match:
            marker = fence_match.group(1)
            fence_char = marker[0]
            fence_len = len(marker)
            offset += len(line)
            continue
        heading_match = HEADING_LINE_RE.match(line_text)
        if heading_match:
            heading = heading_match.group(0).strip()
            headings.append((heading, len(heading_match.group(1)), offset, offset + len(line)))
        offset += len(line)
    return headings


def find_section_span(text: str, heading: str) -> tuple[int, int] | None:
    heading = normalize_heading_title(heading)
    level = len(heading) - len(heading.lstrip("#"))
    headings = markdown_heading_spans(text)
    for index, (candidate, candidate_level, start, _) in enumerate(headings):
        if candidate_level != level or candidate.strip() != heading.strip():
            continue
        end = len(text)
        for _, next_level, next_start, _ in headings[index + 1 :]:
            if next_level <= level:
                end = next_start
                break
        return start, end
    return None


def replace_section(text: str, heading: str, replacement: str) -> str:
    heading = normalize_heading_title(heading)
    span = find_section_span(text, heading)
    if span is None:
        return text.rstrip() + f"\n\n{replacement.rstrip()}\n"
    return text[: span[0]] + replacement.rstrip() + "\n" + text[span[1] :]


def remove_section(text: str, heading: str) -> str:
    heading = normalize_heading_title(heading, default="")
    if not heading:
        return text
    span = find_section_span(text, heading)
    if span is None:
        return text
    return text[: span[0]] + text[span[1] :]


def apply_action(skill_md: str, action: dict[str, Any]) -> str:
    action_type = str(action.get("action", "NOOP")).upper()
    if action_type == "NOOP":
        return skill_md
    if action_type == "CREATE":
        sections = action.get("sections")
        if isinstance(sections, list) and sections:
            result = skill_md.rstrip()
            for section in sections:
                if not isinstance(section, dict):
                    continue
                title = normalize_heading_title(section.get("section_title"))
                content = str(section.get("content") or "").strip()
                result += f"\n\n{title}\n\n{content}\n"
            return result
        title = normalize_heading_title(action.get("section_title"))
        content = str(action.get("content") or "").strip()
        return skill_md.rstrip() + f"\n\n{title}\n\n{content}\n"
    if action_type == "UPDATE":
        target = normalize_heading_title(action.get("target_title"), default="")
        new_content = str(action.get("new_content") or "").strip()
        if not target:
            return skill_md
        return replace_section(skill_md, target, f"{target}\n\n{new_content}")
    if action_type == "MERGE":
        result = skill_md
        for source in action.get("source_titles") or []:
            result = remove_section(result, normalize_heading_title(source, default=""))
        title = normalize_heading_title(action.get("merged_title"), default="## Merged")
        content = str(action.get("merged_content") or "").strip()
        return result.rstrip() + f"\n\n{title}\n\n{content}\n"
    if action_type == "PRUNE":
        return remove_section(skill_md, normalize_heading_title(action.get("target_title"), default=""))
    return skill_md


def split_markdown_section(content: str) -> tuple[str | None, str]:
    lines = str(content or "").strip().splitlines()
    if lines and re.match(r"^##\s+\S", lines[0]):
        return lines[0].strip(), "\n".join(lines[1:]).strip()
    return None, str(content or "").strip()


def canonicalize_action(action: dict[str, Any]) -> dict[str, Any]:
    raw_type = action.get("action", action.get("type", "NOOP"))
    action_type = str(raw_type or "NOOP").upper()
    if action_type not in VALID_ACTIONS:
        return {"action": "NOOP"}

    if action_type == "NOOP":
        return {"action": "NOOP"}

    if action_type == "CREATE":
        sections = action.get("sections")
        if isinstance(sections, list) and sections:
            normalized_sections = []
            for section in sections:
                if not isinstance(section, dict):
                    continue
                title = section.get("section_title")
                content = section.get("content", "")
                inferred_title, body = split_markdown_section(str(content))
                normalized_sections.append(
                    {
                        "section_title": str(title or inferred_title or "## New Skill Section").strip(),
                        "content": str(body if inferred_title and not title else content).strip(),
                    }
                )
            if normalized_sections:
                return {
                    "action": "CREATE",
                    "sections": [
                        {
                            "section_title": normalize_heading_title(section["section_title"], default="## New Skill Section"),
                            "content": section["content"],
                        }
                        for section in normalized_sections
                    ],
                }
        title = action.get("section_title")
        content = action.get("content", "")
        inferred_title, body = split_markdown_section(str(content))
        return {
            "action": "CREATE",
            "sections": [
                {
                    "section_title": normalize_heading_title(title or inferred_title, default="## New Skill Section"),
                    "content": str(body if inferred_title and not title else content).strip(),
                }
            ],
        }

    if action_type == "UPDATE":
        if "target_title" in action and "new_content" in action:
            return {
                "action": "UPDATE",
                "target_title": normalize_heading_title(action.get("target_title"), default=""),
                "new_content": str(action.get("new_content") or "").strip(),
            }
        # Some strong models emit patch-like {type, path, content}. Convert an
        # additive subsection patch into CREATE so the supervised target remains
        # one of our valid action schemas instead of preserving foreign schema.
        if "content" in action:
            inferred_title, body = split_markdown_section(str(action.get("content") or ""))
            if inferred_title:
                return {
                    "action": "CREATE",
                    "sections": [{"section_title": inferred_title, "content": body}],
                }
        target = str(action.get("path") or action.get("target") or "").strip()
        content = str(action.get("content") or "").strip()
        if target and content:
            if not target.startswith("##"):
                target = "## " + target.strip("/").replace("/", " / ")
            return {"action": "UPDATE", "target_title": normalize_heading_title(target, default=""), "new_content": content}
        return {"action": "NOOP"}

    if action_type == "MERGE":
        return {
            "action": "MERGE",
            "source_titles": [normalize_heading_title(item, default="") for item in action.get("source_titles", [])],
            "merged_title": normalize_heading_title(action.get("merged_title"), default="## Merged"),
            "merged_content": str(action.get("merged_content") or "").strip(),
        }

    if action_type == "PRUNE":
        return {"action": "PRUNE", "target_title": normalize_heading_title(action.get("target_title"), default="")}

    return {"action": "NOOP"}


def validate_action_schema(action: dict[str, Any]) -> bool:
    action_type = action.get("action")
    if action_type == "NOOP":
        return set(action) == {"action"}
    if action_type == "CREATE":
        sections = action.get("sections")
        if isinstance(sections, list) and sections:
            return all(
                isinstance(section, dict)
                and bool(section.get("section_title"))
                and "content" in section
                for section in sections
            )
        return bool(action.get("section_title")) and "content" in action
    if action_type == "UPDATE":
        return bool(action.get("target_title")) and "new_content" in action
    if action_type == "MERGE":
        return bool(action.get("source_titles")) and bool(action.get("merged_title")) and "merged_content" in action
    if action_type == "PRUNE":
        return bool(action.get("target_title"))
    return False


def parse_skill_manager_output_strict(text: str) -> tuple[str, dict[str, Any], list[str]]:
    """Parse the required tagged response without silently converting errors to NOOP."""
    think, _ = parse_skill_manager_output(text)
    errors: list[str] = []
    if not think.strip():
        errors.append("empty_think")
    if re.search(r"</?think>", think, flags=re.IGNORECASE):
        errors.append("nested_think")

    action_matches = re.findall(r"<action>(.*?)</action>", text, flags=re.DOTALL | re.IGNORECASE)
    if len(action_matches) != 1:
        errors.append("missing_action_block" if not action_matches else "multiple_action_blocks")
        return think, {"action": "NOOP"}, errors

    try:
        raw_action = json.loads(action_matches[0].strip())
    except json.JSONDecodeError:
        errors.append("invalid_action_json")
        return think, {"action": "NOOP"}, errors
    if not isinstance(raw_action, dict):
        errors.append("action_not_object")
        return think, {"action": "NOOP"}, errors

    raw_type = str(raw_action.get("action", raw_action.get("type", "")) or "").upper()
    if raw_type not in VALID_ACTIONS:
        errors.append("unknown_action")
        return think, {"action": "NOOP"}, errors

    action = canonicalize_action(raw_action)
    if not validate_action_schema(action):
        errors.append("invalid_action_schema")
    return think, action, errors


def normalize_think_text(think: str) -> str:
    text = str(think or "").strip()
    # Teacher models sometimes return the requested rationale already wrapped
    # in tags. Strip wrappers so serialized SFT responses always contain one
    # outer <think> block.
    while True:
        match = re.fullmatch(r"\s*<think>\s*(.*?)\s*</think>\s*", text, flags=re.DOTALL | re.IGNORECASE)
        if not match:
            break
        next_text = match.group(1).strip()
        if next_text == text:
            break
        text = next_text
    return re.sub(r"</?think>", "", text, flags=re.IGNORECASE).strip()


def format_skill_manager_response(think: str, action: dict[str, Any]) -> str:
    return (
        "<think>\n"
        + normalize_think_text(think)
        + "\n</think>\n<action>\n"
        + json.dumps(action, ensure_ascii=False)
        + "\n</action>"
    )


def parse_skill_manager_output(text: str) -> tuple[str, dict[str, Any]]:
    think_match = re.search(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    action_match = re.search(r"<action>(.*?)</action>", text, flags=re.DOTALL | re.IGNORECASE)
    if think_match:
        think = think_match.group(1).strip()
    elif "</think>" in text.lower():
        # DeepSeek-R1-style chat templates often prefill the opening <think> token.
        # OpenAI-compatible servers return only generated content, so the response can
        # start with reasoning text and include only the closing tag before <action>.
        end_tag = re.search(r"</think>", text, flags=re.IGNORECASE)
        think = text[: end_tag.start()].strip() if end_tag else ""
    else:
        think = ""
    if not action_match:
        raw_action = _recover_json_action_text(text)
        if raw_action is None:
            return think, {"action": "NOOP"}
    else:
        raw_action = action_match.group(1).strip()

    try:
        action = json.loads(raw_action)
    except json.JSONDecodeError:
        fixed = re.sub(r",\s*([}\]])", r"\1", raw_action)
        try:
            action = json.loads(fixed)
        except json.JSONDecodeError:
            action = {"action": "NOOP"}

    return think, canonicalize_action(action)


def _recover_json_action_text(text: str) -> str | None:
    """Recover R1 outputs that put action JSON in a code fence or as bare JSON."""
    search_text = text
    end_tag = re.search(r"</think>", text, flags=re.IGNORECASE)
    if end_tag:
        search_text = text[end_tag.end() :]

    fence_matches = list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", search_text, flags=re.DOTALL | re.IGNORECASE))
    for match in reversed(fence_matches):
        candidate = match.group(1).strip()
        if '"action"' in candidate:
            return candidate

    decoder = json.JSONDecoder()
    for match in reversed(list(re.finditer(r"\{", search_text))):
        candidate = search_text[match.start() :].strip()
        try:
            obj, end = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "action" in obj:
            return candidate[:end]
    return None
