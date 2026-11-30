import numpy as np
import torch
from tensordict import TensorDict

from recipe.g_skill.reward import apply_invalid_action_penalty
from verl.protocol import DataProto


def _batch_with_invalid_action():
    return DataProto(
        batch=TensorDict(
            {
                "prompts": torch.tensor([[1, 2], [1, 2]]),
                "attention_mask": torch.ones((2, 5), dtype=torch.long),
                "input_ids": torch.ones((2, 5), dtype=torch.long),
                "token_level_scores": torch.tensor(
                    [[0.0, 0.0, 10.0], [0.0, 0.0, 4.0]]
                ),
                "step_rewards": torch.tensor([10.0, 4.0]),
            },
            batch_size=[2],
        ),
        non_tensor_batch={
            "is_action_valid": np.array([False, True]),
        },
    )


def test_g_skill_invalid_action_reward_is_replaced():
    batch = _batch_with_invalid_action()

    result, metrics = apply_invalid_action_penalty(
        batch,
        invalid_action_penalty_coef=0.1,
    )

    torch.testing.assert_close(
        result.batch["token_level_scores"][0],
        torch.tensor([0.0, 0.0, -0.1]),
    )
    torch.testing.assert_close(
        result.batch["token_level_scores"][1],
        torch.tensor([0.0, 0.0, 4.0]),
    )
    torch.testing.assert_close(
        result.batch["step_rewards"], torch.tensor([-0.1, 4.0])
    )
    assert metrics["episode/valid_action_ratio"] == 0.5
