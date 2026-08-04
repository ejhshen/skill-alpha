from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from skill_alpha_rl.reward_compare import (
    finalize_group_noop_rewards,
    score_skill_alpha_action,
)


def reward_output(
    *,
    group_id: str,
    action_type: str,
    score: float,
    action_valid: bool = True,
    decision_source: str = "benchmark_compare",
) -> dict:
    return {
        "reward_score": score,
        "reward_extra_info": {
            "score": score,
            "acc": score,
            "action_type": action_type,
            "action_valid": action_valid,
            "decision_source": decision_source,
            "reward_group_id": group_id,
        },
    }


class GroupNoopRewardTests(unittest.TestCase):
    def test_noop_is_zero_when_an_edit_improves(self) -> None:
        outputs = [
            reward_output(group_id="sample-a", action_type="UPDATE", score=1.0),
            reward_output(
                group_id="sample-a",
                action_type="NOOP",
                score=0.0,
                decision_source="noop_pending_group_comparison",
            ),
        ]

        finalized = finalize_group_noop_rewards(outputs)

        self.assertEqual(finalized[1]["reward_score"], 0.0)
        self.assertEqual(
            finalized[1]["reward_extra_info"]["decision_source"],
            "noop_group_blocked_by_improving_edit",
        )

    def test_noop_is_one_when_no_valid_edit_improves(self) -> None:
        outputs = [
            reward_output(group_id="sample-b", action_type="CREATE", score=0.0),
            reward_output(
                group_id="sample-b",
                action_type="NOOP",
                score=0.0,
                decision_source="noop_pending_group_comparison",
            ),
        ]

        finalized = finalize_group_noop_rewards(outputs)

        self.assertEqual(finalized[1]["reward_score"], 1.0)
        self.assertEqual(
            finalized[1]["reward_extra_info"]["decision_source"],
            "noop_group_fallback",
        )

    def test_groups_are_isolated(self) -> None:
        outputs = [
            reward_output(group_id="sample-c", action_type="UPDATE", score=1.0),
            reward_output(
                group_id="sample-d",
                action_type="NOOP",
                score=0.0,
                decision_source="noop_pending_group_comparison",
            ),
        ]

        finalized = finalize_group_noop_rewards(outputs)

        self.assertEqual(finalized[1]["reward_score"], 1.0)


class MalformedActionRewardTests(unittest.TestCase):
    def test_malformed_action_is_not_converted_to_rewarded_noop(self) -> None:
        current_skill = (
            "## Procedure\n\nApply the verified reusable workflow.\n\n"
            "## Verification\n\nCheck the environment result before completion.\n"
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            result = score_skill_alpha_action(
                solution_str="<think>broken</think><action>{not json}</action>",
                ground_truth={},
                extra_info={
                    "sample_id": "malformed-a",
                    "current_skill": current_skill,
                    "reward_mode": "target_action",
                    "target_action": {"action": "NOOP"},
                },
                cache_root=Path(tmp_dir),
            )

        self.assertEqual(result.score, 0.0)
        self.assertFalse(result.action_valid)
        self.assertEqual(result.reward_error, "malformed_action")
        self.assertIn("invalid_action_json", result.extra["parse_errors"])


if __name__ == "__main__":
    unittest.main()
