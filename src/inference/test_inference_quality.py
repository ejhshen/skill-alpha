from __future__ import annotations

import unittest
from types import SimpleNamespace

from inference.skill_alpha_inference import infer_one
from skill_alpha_rl.skill_actions import find_section_span
from skill_alpha_rl.skill_quality import check_skill_edit_quality, has_duplicate_heading


class FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0
        self.temperatures: list[float] = []
        self.messages: list[list[dict[str, str]]] = []

    def chat(self, messages, **_kwargs):
        self.messages.append(messages)
        self.temperatures.append(_kwargs["temperature"])
        response = self.responses[min(self.calls, len(self.responses) - 1)]
        self.calls += 1
        return SimpleNamespace(
            content=response,
            model="fake-skill-alpha",
            latency_sec=0.01,
        )


def tagged(action_json: str, think: str = "Inspect the proposed edit.") -> str:
    return f"<think>{think}</think><action>{action_json}</action>"


class MarkdownQualityTests(unittest.TestCase):
    def test_code_comments_are_not_markdown_sections(self) -> None:
        skill = "## Procedure\n\n```python\n# Load data\n# Load data\n```\n"
        self.assertFalse(has_duplicate_heading(skill))
        self.assertIsNone(find_section_span(skill, "# Load data"))

    def test_duplicate_document_heading_is_rejected(self) -> None:
        skill = "## A\none\n\n## A\ntwo\n"
        report = check_skill_edit_quality(
            current_skill=skill,
            action={"action": "NOOP"},
            candidate_skill=skill,
        )
        self.assertIn("duplicate_heading", report.hard_failures)


class InferenceRetryTests(unittest.TestCase):
    def test_valid_action_without_think_is_accepted_with_explicit_status(self) -> None:
        client = FakeClient(
            [
                '<action>{"action":"NOOP"}</action>'
            ]
        )
        result = infer_one(
            client=client,
            current_skill="## Procedure\n\nApply the reusable procedure and verify the result.\n",
            evidence_text="The evidence supports a reusable procedure.",
            max_tokens=512,
            temperature=0.6,
            quality_max_attempts=5,
        )
        self.assertEqual(client.calls, 1)
        self.assertFalse(result["generation_failed"])
        self.assertEqual(result["quality_status"], "accepted_action_without_think")
        self.assertIn("empty_think", result["quality_report"]["warnings"])
        self.assertIn("## Procedure", result["next_skill"])

    def test_retries_body_repeated_heading_then_accepts_repair(self) -> None:
        client = FakeClient(
            [
                tagged(
                    '{"action":"UPDATE","target_title":"## A",'
                    '"new_content":"## A\\n\\nnew body"}'
                ),
                tagged(
                    '{"action":"UPDATE","target_title":"## A",'
                    '"new_content":"new body"}'
                ),
            ]
        )
        result = infer_one(
            client=client,
            current_skill="## A\n\nold body\n",
            evidence_text="The evidence supports replacing the old body.",
            max_tokens=512,
            temperature=0.6,
            quality_max_attempts=5,
        )
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.temperatures, [0.6, 0.6])
        self.assertEqual(result["quality_status"], "accepted")
        self.assertEqual(result["quality_attempt_count"], 2)
        self.assertEqual(result["next_skill"].count("## A"), 1)
        self.assertIn("body_repeats_heading", result["attempts"][0]["quality_report"]["hard_failures"])

    def test_exhausted_retries_keep_current_skill(self) -> None:
        response = tagged(
            '{"action":"CREATE","sections":['
            '{"section_title":"## A","content":"duplicate"}]}'
        )
        client = FakeClient([response])
        current_skill = "## A\n\nexisting\n"
        result = infer_one(
            client=client,
            current_skill=current_skill,
            evidence_text="More evidence.",
            max_tokens=512,
            temperature=0.6,
            quality_max_attempts=5,
        )
        self.assertEqual(client.calls, 5)
        self.assertTrue(result["generation_failed"])
        self.assertEqual(result["quality_status"], "rejected_keep_current")
        self.assertEqual(result["next_skill"], current_skill)

    def test_invalid_json_is_not_silently_accepted_as_noop(self) -> None:
        invalid = "<think>bad json</think><action>{not json}</action>"
        valid = tagged(
            '{"action":"UPDATE","target_title":"## Procedure",'
            '"new_content":"Do the supported operation and verify its result."}',
            think="The evidence supports updating the procedure.",
        )
        client = FakeClient([invalid, valid])
        result = infer_one(
            client=client,
            current_skill="## Procedure\n\nOld guidance.\n",
            evidence_text="A reusable procedure is present.",
            max_tokens=512,
            temperature=0.6,
            quality_max_attempts=5,
        )
        self.assertEqual(client.calls, 2)
        self.assertIn("invalid_action_json", result["attempts"][0]["parse_errors"])
        self.assertFalse(result["generation_failed"])

    def test_near_limit_create_is_rejected_then_update_is_accepted(self) -> None:
        client = FakeClient(
            [
                tagged(
                    '{"action":"CREATE","sections":['
                    '{"section_title":"## New Section","content":"new guidance"}]}'
                ),
                tagged(
                    '{"action":"UPDATE","target_title":"## A",'
                    '"new_content":"Retain only concise, reusable, verified guidance."}'
                ),
            ]
        )
        current_skill = "## A\n\n" + ("x" * 810)
        result = infer_one(
            client=client,
            current_skill=current_skill,
            evidence_text="The evidence supports compressing the existing guidance.",
            max_tokens=512,
            temperature=0.6,
            quality_max_attempts=5,
            max_skill_chars=1000,
            create_disable_ratio=0.8,
        )
        self.assertEqual(client.calls, 2)
        self.assertEqual(client.temperatures, [0.6, 0.6])
        self.assertIn(
            "CREATE is not allowed. Choose exactly one of UPDATE, MERGE, PRUNE, or NOOP",
            client.messages[0][-1]["content"],
        )
        self.assertIn(
            "create_disallowed_near_limit",
            result["attempts"][0]["quality_report"]["hard_failures"],
        )
        retry_prompt = client.messages[1][-1]["content"]
        self.assertIn(
            "Allowed action types for this retry: UPDATE, MERGE, PRUNE, NOOP.",
            retry_prompt,
        )
        self.assertEqual(result["action"]["action"], "UPDATE")
        self.assertFalse(result["generation_failed"])

    def test_zero_temperature_is_rejected(self) -> None:
        client = FakeClient([tagged('{"action":"NOOP"}')])
        with self.assertRaisesRegex(ValueError, "temperature must be greater than 0"):
            infer_one(
                client=client,
                current_skill="",
                evidence_text="Evidence.",
                max_tokens=512,
                temperature=0.0,
                quality_max_attempts=5,
            )


if __name__ == "__main__":
    unittest.main()
