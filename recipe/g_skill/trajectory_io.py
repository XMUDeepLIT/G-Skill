"""Compact per-trajectory JSON recording for G-Skill rollouts."""

from __future__ import annotations

import json
import os
import re
from typing import Any, Iterable, List, Mapping, Optional


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return repr(value)


def _scalar(value: Any) -> Any:
    converted = _jsonable(value)
    if isinstance(converted, list) and len(converted) == 1:
        return converted[0]
    return converted


def experiment_output_dir(config) -> str:
    """Resolve the output root shared by trajectories and skill state."""
    trainer_cfg = config.trainer
    checkpoint_dir = trainer_cfg.get("default_local_dir")
    if checkpoint_dir:
        checkpoint_dir = os.path.abspath(str(checkpoint_dir))
        return (
            os.path.dirname(checkpoint_dir)
            if os.path.basename(checkpoint_dir.rstrip(os.sep)) == "ckpt"
            else checkpoint_dir
        )
    return os.path.abspath(
        os.path.join(
            "outputs",
            str(trainer_cfg.get("project_name", "g-skill")),
            str(trainer_cfg.get("experiment_name", "default")),
        )
    )


class TrajectoryRecorder:
    """Write every completed trajectory as one compact, atomic JSON file."""

    def __init__(self, output_dir: str, enabled: bool = True) -> None:
        self.output_dir = os.path.abspath(output_dir)
        self.enabled = bool(enabled)

    @classmethod
    def from_config(cls, config) -> "TrajectoryRecorder":
        cfg = config.get("g_skill", {})
        enabled = cfg.get("save_trajectories", True)
        output_dir = cfg.get("trajectory_output_dir")
        if not output_dir:
            output_dir = os.path.join(experiment_output_dir(config), "trajectories")
        return cls(str(output_dir), enabled=enabled)

    def record_batch(
        self,
        trajectories: Iterable[List[Mapping[str, Any]]],
        episode_rewards: Iterable[Any],
        episode_lengths: Iterable[Any],
        trajectory_ids: Iterable[Any],
        tool_callings: Optional[Iterable[Any]] = None,
        split: str = "train",
        rollout_step: int = 0,
    ) -> List[str]:
        if not self.enabled:
            return []

        trajectory_list = list(trajectories)
        rewards = list(episode_rewards)
        lengths = list(episode_lengths)
        ids = list(trajectory_ids)
        tools = list(tool_callings) if tool_callings is not None else [None] * len(ids)
        if not (len(trajectory_list) == len(rewards) == len(lengths) == len(ids) == len(tools)):
            raise ValueError("Trajectory metadata lengths do not match")

        step_dir = os.path.join(self.output_dir, split, str(int(rollout_step)))
        written_paths = []
        for trajectory, reward, length, trajectory_id, tool_count in zip(
            trajectory_list, rewards, lengths, ids, tools
        ):
            active_steps = [
                step for step in trajectory
                if bool(_scalar(step.get("active_masks", True)))
            ]
            task = None
            task_uid = None
            steps = []
            for step_index, step in enumerate(active_steps):
                task = task if task is not None else step.get(
                    "task_description", step.get("task")
                )
                task_uid = task_uid if task_uid is not None else step.get(
                    "task_uid", step.get("uid")
                )
                steps.append(
                    {
                        "step": step_index,
                        "llm_input": _jsonable(step.get("llm_input", "")),
                        "llm_output": _jsonable(step.get("llm_output", "")),
                        "prompt_tokens": _scalar(step.get("prompt_tokens", 0)),
                        "observation": _jsonable(step.get("observation", "")),
                        "anchor": _jsonable(
                            step.get("skill_anchor_obs", step.get("anchor_obs"))
                        ),
                        "graphgpo_anchor": _jsonable(step.get("anchor_obs")),
                        "admissible_actions": _jsonable(step.get("admissible_actions", [])),
                        "action": _jsonable(
                            step.get("executed_actions", step.get("text_actions"))
                        ),
                        "next_anchor": _jsonable(
                            step.get("skill_next_obs", step.get("next_obs"))
                        ),
                        "next_observation": _jsonable(
                            step.get(
                                "skill_next_observation",
                                step.get("skill_next_obs", step.get("next_obs")),
                            )
                        ),
                        "graphgpo_next_anchor": _jsonable(step.get("next_obs")),
                        "reward": _scalar(step.get("rewards", 0.0)),
                        "is_action_valid": bool(
                            _scalar(step.get("is_action_valid", True))
                        ),
                        "is_action_admissible": bool(
                            _scalar(step.get("is_action_admissible", True))
                        ),
                        "is_skill_self_loop": bool(
                            _scalar(step.get("is_skill_self_loop", False))
                        ),
                        "retrieved_task_skill": _jsonable(step.get("task_skill", [])),
                        "retrieved_task_skill_similarities": _jsonable(
                            step.get("task_skill_similarities", [])
                        ),
                        "retrieved_step_skill": _jsonable(step.get("step_skill", [])),
                        "retrieved_step_skill_similarities": _jsonable(
                            step.get("step_skill_similarities", [])
                        ),
                    }
                )

            payload = {
                "trajectory_id": str(trajectory_id),
                "task_uid": _jsonable(task_uid),
                "task": _jsonable(task),
                "split": split,
                "rollout_step": int(rollout_step),
                "episode_reward": _scalar(reward),
                "episode_length": _scalar(length),
                "tool_callings": _scalar(tool_count),
                "steps": steps,
            }
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(trajectory_id))
            group_id = task_uid if task_uid is not None else f"ungrouped_{trajectory_id}"
            safe_group_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(group_id))
            group_dir = os.path.join(step_dir, safe_group_id)
            os.makedirs(group_dir, exist_ok=True)
            path = os.path.join(group_dir, f"{safe_id}.json")
            temporary_path = path + ".tmp"
            with open(temporary_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(temporary_path, path)
            written_paths.append(path)
        return written_paths
