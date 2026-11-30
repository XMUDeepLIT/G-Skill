#!/usr/bin/env python3
"""Rebuild a G-Skill graph snapshot at an exact training rollout step.

Useful when training continued past the target evaluation step (e.g. step 140)
and you want to reconstruct the exact skill graph accumulated up to that step
from saved training trajectories.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from recipe.g_skill.step_skill import RuleBasedSkillGraph


class PrefixReplayGraph(RuleBasedSkillGraph):
    """Skip query-only indexes until all transitions have been replayed."""

    def _rebuild(self) -> None:
        pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-rollouts", type=int, default=140)
    parser.add_argument("--environment", choices=("alfworld", "webshop"), default="alfworld")
    parser.add_argument("--verify-checkpoint", type=Path, help="Verify trajectory timestamps against this checkpoint")
    return parser.parse_args()


def load_trajectory(path: Path) -> tuple[list[dict], float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    task_uid = str(payload["task_uid"])
    task = str(payload["task"])
    steps = []
    for raw in payload.get("steps", []):
        steps.append(
            {
                "active_masks": True,
                "task_uid": task_uid,
                "task_description": task,
                "skill_anchor_obs": raw.get("anchor", ""),
                "skill_observation": raw.get("observation", raw.get("anchor", "")),
                "skill_next_obs": raw.get("next_anchor", ""),
                "executed_actions": raw.get("action", ""),
                "is_action_valid": raw.get("is_action_valid", True),
                "is_action_admissible": raw.get("is_action_admissible", True),
                "is_skill_self_loop": raw.get("is_skill_self_loop", False),
            }
        )
    return steps, float(payload.get("episode_reward", 0.0))


def main() -> None:
    args = parse_args()
    train_root = args.trajectory_root / "train"
    rollout_dirs = sorted(
        (path for path in train_root.iterdir() if path.is_dir() and path.name.isdigit()),
        key=lambda path: int(path.name),
    )
    selected = rollout_dirs[: args.train_rollouts]
    if len(selected) != args.train_rollouts:
        raise RuntimeError(
            f"Expected {args.train_rollouts} train rollouts in {train_root}, "
            f"found {len(selected)}"
        )
    if args.verify_checkpoint:
        if args.verify_checkpoint.name != f"global_step_{args.train_rollouts}":
            raise ValueError("Checkpoint step and rollout prefix length differ")
        cutoff = (args.verify_checkpoint / "data.pt").stat().st_mtime_ns

    args.output.mkdir(parents=True, exist_ok=True)
    for stale in args.output.glob("*.json"):
        stale.unlink()

    graph = PrefixReplayGraph(
        enabled=True,
        task_enabled=True,
        step_enabled=True,
        task_top_k=1,
        top_k_states=2,
        top_k_actions=3,
        task_similarity_weight=0.5,
        observation_similarity_weight=0.5,
        environment_name=(
            "alfworld/AlfredTWEnv"
            if args.environment == "alfworld"
            else "webshop/WebAgentTextEnv"
        ),
    )
    trajectory_count = 0
    for rollout_dir in selected:
        trajectories, rewards = [], []
        files = sorted(rollout_dir.rglob("*.json"))
        if args.verify_checkpoint and (
            len(files) != 128 or any(path.stat().st_mtime_ns > cutoff for path in files)
        ):
            raise ValueError(f"Unexpected trajectory count or timestamp: {rollout_dir}")
        for path in files:
            trajectory, reward = load_trajectory(path)
            trajectories.append(trajectory)
            rewards.append(reward)
        graph.learn_from_trajectories(trajectories, rewards)
        trajectory_count += len(trajectories)

    RuleBasedSkillGraph._rebuild(graph)
    graph.save(str(args.output))
    metadata = {
        "environment": args.environment,
        "train_rollouts": args.train_rollouts,
        "selected_rollout_indices": [int(path.name) for path in selected],
        "trajectory_count": trajectory_count,
        "graph_stats": graph.stats(),
    }
    (args.output / f"_step{args.train_rollouts}_metadata").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
