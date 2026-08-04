from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from verl import DataProto
from verl.experimental.reward_loop.reward_manager.base import RewardManagerBase

from skill_alpha_rl.bootstrap import configure_imports
from skill_alpha_rl.reward_compare import finalize_group_noop_rewards, score_skill_alpha_action

configure_imports()


def _as_plain(value: Any) -> Any:
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


class SkillAlphaRewardManager(RewardManagerBase):
    """Reward manager for Skill-Alpha action editing RL.

    It decodes the actor response, applies the proposed skill edit, and returns a
    scalar reward. Expensive environment comparison is delegated to
    skill_alpha_rl.reward_compare and cached on disk.
    """

    def __init__(self, config, tokenizer, compute_score=None, reward_router_address=None, reward_model_tokenizer=None):
        super().__init__(config, tokenizer, compute_score)
        default_cache = Path(__file__).resolve().parents[2] / "outputs" / "rl_cache"
        self.cache_root = os.environ.get("SKILL_ALPHA_RL_CACHE_ROOT", str(default_cache))

    async def run_single(self, data: DataProto) -> dict:
        assert len(data) == 1, "Only support single data item"
        data_item = data[0]
        response_ids = data_item.batch["responses"]
        response_length = response_ids.shape[-1]
        valid_response_length = data_item.batch["attention_mask"][-response_length:].sum()
        valid_response_ids = response_ids[:valid_response_length]
        response_str = await self.loop.run_in_executor(
            None,
            lambda: self.tokenizer.decode(valid_response_ids, skip_special_tokens=True),
        )

        reward_model = _as_plain(data_item.non_tensor_batch.get("reward_model", {})) or {}
        ground_truth = reward_model.get("ground_truth", {}) if isinstance(reward_model, dict) else {}
        extra_info = _as_plain(data_item.non_tensor_batch.get("extra_info", {})) or {}
        if not isinstance(extra_info, dict):
            extra_info = {"raw_extra_info": str(extra_info)}

        rollout_uid = _as_plain(data_item.non_tensor_batch.get("uid", ""))
        reward_group_id = str(
            rollout_uid
            or extra_info.get("reward_group_id")
            or extra_info.get("sample_id")
            or extra_info.get("example_id")
            or ""
        )

        result = await self.loop.run_in_executor(
            None,
            lambda: score_skill_alpha_action(
                solution_str=response_str,
                ground_truth=ground_truth if isinstance(ground_truth, dict) else {},
                extra_info=extra_info,
                cache_root=self.cache_root,
            ),
        )
        reward_extra_info = result.to_extra_info()
        reward_extra_info["reward_group_id"] = reward_group_id
        return {"reward_score": float(result.score), "reward_extra_info": reward_extra_info}

    @classmethod
    def postprocess_batch_outputs(cls, data: DataProto, outputs: list[dict]) -> list[dict]:
        """Apply reward rules that require all sampled actions for one prompt."""
        del data
        return finalize_group_noop_rewards(outputs)
