"""G-Skill ALFWorld actors with deterministic all-game evaluation support.

The official GraphGPO environment samples one game per seeded worker.  Main
evaluation instead requires a one-to-one mapping between validation workers
and the ordered ALFWorld game list.  Keep that protocol-specific behavior in
the G-Skill recipe so the upstream GraphGPO recipe remains unchanged.
"""

from __future__ import annotations

import os

import gymnasium as gym
import ray

from recipe.GraphGPO.alfworld_envs import (
    AlfworldEnvs,
    AlfworldWorker,
    get_environment,
    load_config_file,
)


def fixed_gamefiles_for_evaluation(base_env, *, is_train, eval_all_games, env_num):
    """Return the ordered validation games or ``None`` for sampled rollout."""
    if is_train or not eval_all_games:
        return None
    gamefiles = list(base_env.game_files)
    if env_num != len(gamefiles):
        raise ValueError(
            f"eval_all_games requires env_num={len(gamefiles)}, got {env_num}"
        )
    return gamefiles


class GSkillAlfworldWorker(AlfworldWorker):
    """GraphGPO-compatible worker optionally pinned to one gamefile."""

    def __init__(self, config, seed, base_env, fixed_gamefile=None):
        if fixed_gamefile is not None:
            # Ray serializes ``base_env`` for each constructor call, so this
            # mutation is isolated to the receiving actor.
            base_env.game_files = [fixed_gamefile]
            base_env.num_games = 1
        super().__init__(config, seed, base_env)

    def ready(self):
        """Initialization barrier used to bound concurrent actor startup."""
        return True


class GSkillAlfworldEnvs(AlfworldEnvs):
    """GraphGPO ALFWorld vector env with fixed-game validation assignment."""

    def __init__(
        self,
        alf_config_path,
        seed,
        env_num,
        group_n,
        resources_per_worker,
        is_train=True,
        env_kwargs=None,
    ):
        gym.Env.__init__(self)
        if not ray.is_initialized():
            ray.init()

        env_kwargs = env_kwargs or {}
        eval_dataset = env_kwargs.get("eval_dataset", "eval_in_distribution")
        config = load_config_file(alf_config_path)
        env_type = config["env"]["type"]
        base_env = get_environment(env_type)(
            config,
            train_eval="train" if is_train else eval_dataset,
        )
        fixed_gamefiles = fixed_gamefiles_for_evaluation(
            base_env,
            is_train=is_train,
            eval_all_games=bool(env_kwargs.get("eval_all_games", False)),
            env_num=env_num,
        )

        self.multi_modal = env_type == "AlfredThorEnv"
        self.fixed_gamefiles = fixed_gamefiles
        self.num_processes = env_num * group_n
        self.group_n = group_n
        env_worker = ray.remote(**resources_per_worker)(GSkillAlfworldWorker)
        self.workers = []
        pending_ready = []
        startup_batch_size = max(
            1,
            int(os.environ.get("ALFWORLD_ACTOR_STARTUP_BATCH_SIZE", "16")),
        )
        for index in range(self.num_processes):
            fixed_gamefile = (
                fixed_gamefiles[index] if fixed_gamefiles is not None else None
            )
            worker = env_worker.remote(
                config,
                seed + (index // group_n),
                base_env,
                fixed_gamefile,
            )
            self.workers.append(worker)
            pending_ready.append(worker.ready.remote())
            if len(pending_ready) >= startup_batch_size:
                ray.get(pending_ready)
                pending_ready.clear()
        if pending_ready:
            ray.get(pending_ready)

        self.prev_admissible_commands = [None] * self.num_processes


def build_gskill_alfworld_envs(
    alf_config_path,
    seed,
    env_num,
    group_n,
    resources_per_worker,
    is_train=True,
    env_kwargs=None,
):
    return GSkillAlfworldEnvs(
        alf_config_path,
        seed,
        env_num,
        group_n,
        resources_per_worker,
        is_train,
        env_kwargs,
    )
