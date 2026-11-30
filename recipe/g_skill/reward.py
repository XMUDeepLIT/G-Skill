"""G-Skill-specific reward transformations."""

import numpy as np

from verl import DataProto


def apply_invalid_action_penalty(
    data: DataProto,
    invalid_action_penalty_coef: float,
):
    """Replace every invalid action's reward with a fixed negative value."""
    token_scores = data.batch["token_level_scores"]
    step_rewards = data.batch.get("step_rewards")

    for index in range(len(data)):
        item = data[index]
        if bool(np.asarray(item.non_tensor_batch["is_action_valid"]).item()):
            continue

        prompt_length = item.batch["prompts"].shape[-1]
        response_length = int(item.batch["attention_mask"][prompt_length:].sum())
        token_scores[index].zero_()
        if response_length > 0:
            token_scores[index, response_length - 1] = -invalid_action_penalty_coef
        if step_rewards is not None:
            step_rewards[index] = -invalid_action_penalty_coef

    valid_ratio = np.mean(
        data.non_tensor_batch["is_action_valid"].astype(np.float32)
    ).item()
    return data, {"episode/valid_action_ratio": valid_ratio}
