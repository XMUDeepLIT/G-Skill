"""ALFWorld and WebShop environment integration for G-Skill."""

from __future__ import annotations

import os
import re
import uuid

from omegaconf import OmegaConf

from agent_system.environments.base import to_numpy
from recipe.GraphGPO.graphgpo_env_manager import (
    AlfWorldEnvironmentManager as GraphAlfWorldEnvironmentManager,
    WebshopEnvironmentManager as GraphWebshopEnvironmentManager,
    make_envs as make_graphgpo_envs,
    parse_gamefile,
    set_gamefile,
)

from .projections import (
    alfworld_projection,
    filter_alfworld_action_pool,
    webshop_projection,
)
from .prompts import (
    ALFWORLD_TEMPLATE,
    STEP_SKILL_JSON_PLACEHOLDER,
    STEP_SKILL_PROMPT,
    TASK_SKILL_JSON_PLACEHOLDER,
    TASK_SKILL_PROMPT,
    WEBSHOP_STEP_SKILL_PROMPT,
    WEBSHOP_TASK_SKILL_PROMPT,
    WEBSHOP_TEMPLATE,
    format_alfworld_state,
)
from .alfworld_envs import build_gskill_alfworld_envs
TASK_MARKER = "Your task is to: "
WELCOME_PATTERN = re.compile(r"^\s*-=\s*Welcome to TextWorld, ALFRED!\s*=-\s*", re.IGNORECASE)


def task_instance_uid(gamefile) -> str:
    if not gamefile:
        raise ValueError("ALFWorld task instance is missing extra.gamefile")
    return str(uuid.uuid5(uuid.NAMESPACE_URL, os.path.realpath(str(gamefile))))


def webshop_task_instance_uid(task) -> str:
    """Use the shopping instruction as the stable WebShop task identity."""
    normalized_task = " ".join(str(task).split()).lower()
    if not normalized_task:
        raise ValueError("WebShop task instance is missing its instruction")
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"webshop:{normalized_task}"))


def graphgpo_anchor(observation, location_holding, item_history, commands):
    """Match the official GraphGPO ALFWorld anchor representation."""
    return (
        f"{observation} {location_holding} {item_history} "
        f"{','.join(sorted(commands))}"
    )


def is_non_mutating_alfworld_transition(observation, action):
    """Return whether ALFWorld changed only its textual feedback, not state."""
    normalized_observation = " ".join(str(observation).lower().split())
    normalized_action = " ".join(str(action).lower().split())
    action_verb = normalized_action.split(" ", 1)[0] if normalized_action else ""
    return (
        "nothing happens" in normalized_observation
        or action_verb in {"examine", "look", "inventory", "help"}
    )


def stabilize_skill_anchor(observation, action, candidate_anchor, previous_anchor):
    """Collapse informational and failed actions onto the previous Skill node."""
    if is_non_mutating_alfworld_transition(observation, action):
        return previous_anchor
    return candidate_anchor


class GSkillAlfWorldEnvironmentManager(GraphAlfWorldEnvironmentManager):
    def reset(self, kwargs):
        text_obs, image_obs, infos = self.envs.reset()
        raw_text_obs = list(text_obs)
        self.gamefile = parse_gamefile(infos)
        fixed_gamefiles = getattr(self.envs, "fixed_gamefiles", None)
        if fixed_gamefiles is not None:
            actual = [os.path.realpath(str(path)) for path in self.gamefile]
            expected = [os.path.realpath(str(path)) for path in fixed_gamefiles]
            if actual != expected:
                mismatch = next(
                    (
                        index
                        for index, (actual_path, expected_path) in enumerate(
                            zip(actual, expected)
                        )
                        if actual_path != expected_path
                    ),
                    min(len(actual), len(expected)),
                )
                raise RuntimeError(
                    "G-Skill ALFWorld fixed-game validation mismatch at "
                    f"index {mismatch}: expected {expected[mismatch:mismatch + 1]}, "
                    f"got {actual[mismatch:mismatch + 1]}"
                )
            print(
                "[G-Skill] fixed-game validation verified: "
                f"{len(actual)} ordered gamefiles"
            )
        self.task_uids = [task_instance_uid(path) for path in self.gamefile]
        self.memory.reset(batch_size=len(text_obs))
        self.tasks = []
        self.extract_task(text_obs)
        text_obs = [
            WELCOME_PATTERN.sub("", obs.split(TASK_MARKER, 1)[0]).strip()
            if TASK_MARKER in obs else obs
            for obs in text_obs
        ]
        locations, histories = self.get_location_holding(infos)
        states = [
            format_alfworld_state(obs, location, history)
            for obs, location, history in zip(text_obs, locations, histories)
        ]
        self.pre_text_obs = list(states)
        full_commands = [list(pool) for pool in self.envs.get_admissible_commands]
        anchors = [
            graphgpo_anchor(obs, location, history, commands)
            for obs, location, history, commands in zip(
                raw_text_obs, locations, histories, full_commands
            )
        ]
        self.pre_anchor_obs = list(anchors)
        self.pre_skill_anchor_obs = list(anchors)
        self.pre_skill_observations = list(states)
        commands = [filter_alfworld_action_pool(pool) for pool in full_commands]
        return {
            "text": self.build_text_obs(states, commands, init=True),
            "image": image_obs,
            "anchor": anchors,
            "skill_anchor": list(anchors),
            "skill_observation": list(states),
            "observation": list(states),
        }, infos

    def step(self, text_actions):
        current_commands = [filter_alfworld_action_pool(pool) for pool in self.envs.get_admissible_commands]
        actions, valids = self.projection_f(text_actions, current_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        locations, histories = self.get_location_holding(infos)
        states = [
            format_alfworld_state(obs, location, history)
            for obs, location, history in zip(text_obs, locations, histories)
        ]
        full_commands = [list(pool) for pool in self.envs.get_admissible_commands]
        anchors = [
            graphgpo_anchor(obs, location, history, commands)
            for obs, location, history, commands in zip(
                text_obs, locations, histories, full_commands
            )
        ]
        skill_anchors = [
            stabilize_skill_anchor(obs, action, anchor, previous_anchor)
            for obs, action, anchor, previous_anchor in zip(
                text_obs, actions, anchors, self.pre_skill_anchor_obs
            )
        ]
        skill_self_loops = [
            str(next_anchor) == str(previous_anchor)
            for next_anchor, previous_anchor in zip(
                skill_anchors, self.pre_skill_anchor_obs
            )
        ]
        skill_observations = [
            stabilize_skill_anchor(obs, action, state, previous_observation)
            for obs, action, state, previous_observation in zip(
                text_obs, actions, states, self.pre_skill_observations
            )
        ]
        self.memory.store({"text_obs": self.pre_text_obs, "action": actions})
        self.pre_text_obs = list(states)
        self.pre_anchor_obs = list(anchors)
        self.pre_skill_anchor_obs = list(skill_anchors)
        self.pre_skill_observations = list(skill_observations)
        commands = [filter_alfworld_action_pool(pool) for pool in full_commands]
        full_text_obs = self.build_text_obs(states, commands)
        if infos and infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)
        for index, info in enumerate(infos):
            normalized_pool = {
                str(candidate).strip().lower()
                for candidate in current_commands[index]
            }
            info["is_action_valid"] = to_numpy(valids[index])
            info["is_action_admissible"] = (
                str(actions[index]).strip().lower() in normalized_pool
            )
            info["is_skill_self_loop"] = skill_self_loops[index]
            info["action"] = actions[index]
            info["admissible_actions"] = current_commands[index]
        return {
            "text": full_text_obs,
            "image": image_obs,
            "anchor": anchors,
            "skill_anchor": skill_anchors,
            "skill_observation": skill_observations,
            "observation": list(states),
        }, to_numpy(rewards), to_numpy(dones), infos

    def build_text_obs(self, text_obs, admissible_actions, init=False):
        if not init and self.config.env.history_length > 0:
            histories, lengths = self.memory.fetch(
                self.config.env.history_length, obs_key="text_obs", action_key="action"
            )
        else:
            histories, lengths = [""] * len(text_obs), [0] * len(text_obs)
        prompts = []
        for index, observation in enumerate(text_obs):
            action_text = "\n ".join(
                f"'{item}'" for item in filter_alfworld_action_pool(admissible_actions[index])
            )
            task_skill_prompt = (
                TASK_SKILL_PROMPT.format(task_skill=TASK_SKILL_JSON_PLACEHOLDER)
                if self.task_skill_enabled else ""
            )
            step_skill_prompt = (
                STEP_SKILL_PROMPT.format(
                    step_skill=STEP_SKILL_JSON_PLACEHOLDER
                )
                if self.step_skill_enabled else ""
            )
            prompts.append(ALFWORLD_TEMPLATE.format(
                task_skill_prompt=task_skill_prompt,
                step_skill_prompt=step_skill_prompt,
                task_description=self.tasks[index],
                step_count=len(self.memory[index]),
                history_length=lengths[index],
                action_history=histories[index],
                current_step=len(self.memory[index]) + 1,
                current_observation=observation,
                admissible_actions=action_text,
            ))
        return prompts


class GSkillWebshopEnvironmentManager(GraphWebshopEnvironmentManager):
    """Expose WebShop state and action metadata required by G-Skill."""

    @staticmethod
    def _filter_repeated_search_clicks(action_pools, blocked):
        return [
            [
                action
                for action in pool
                if not (
                    should_block
                    and str(action).strip().lower() == "click[search]"
                )
            ]
            for pool, should_block in zip(action_pools, blocked)
        ]

    def _available_action_pools(self, infos):
        return [
            self.format_avail_actions(info["available_actions"])
            for info in infos
        ]

    def reset(self, kwargs):
        text_obs, infos = self.envs.reset()
        self.tasks = self.extract_task(text_obs)
        self.task_uids = [webshop_task_instance_uid(task) for task in self.tasks]
        states = self.format_obs(text_obs)
        self.memory.reset(batch_size=len(states))
        self.pre_text_obs = list(states)
        self.pre_skill_anchor_obs = list(states)
        self.pre_skill_observations = list(states)
        self.current_action_pools = self._available_action_pools(infos)
        self.block_repeated_search_click = [False] * len(states)
        return {
            "text": self.build_text_obs(
                states,
                infos,
                init=True,
                action_pools=self.current_action_pools,
            ),
            "image": None,
            "anchor": list(states),
            "skill_anchor": list(states),
            "skill_observation": list(states),
            "observation": list(states),
        }, infos

    def step(self, text_actions):
        current_action_pools = [list(pool) for pool in self.current_action_pools]
        actions, valids = self.projection_f(text_actions, current_action_pools)
        text_obs, rewards, dones, infos = self.envs.step(actions)
        states = self.format_obs(text_obs)
        skill_anchors = [
            previous if str(state) == str(previous) else state
            for state, previous in zip(states, self.pre_skill_anchor_obs)
        ]
        skill_self_loops = [
            str(state) == str(previous)
            for state, previous in zip(skill_anchors, self.pre_skill_anchor_obs)
        ]
        self.memory.store({"text_obs": self.pre_text_obs, "action": actions})
        self.pre_text_obs = list(states)
        self.pre_skill_anchor_obs = list(skill_anchors)
        self.pre_skill_observations = list(skill_anchors)
        self.block_repeated_search_click = [
            str(action).strip().lower() == "click[search]" and is_self_loop
            for action, is_self_loop in zip(actions, skill_self_loops)
        ]
        self.current_action_pools = self._filter_repeated_search_clicks(
            self._available_action_pools(infos),
            self.block_repeated_search_click,
        )
        prompts = self.build_text_obs(
            states,
            infos,
            action_pools=self.current_action_pools,
        )

        for index, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[index])
            normalized_action = str(actions[index]).strip().lower()
            normalized_pool = {
                str(candidate).strip().lower()
                for candidate in current_action_pools[index]
            }
            action_is_available = normalized_action in normalized_pool
            if normalized_action.startswith("search["):
                action_is_available = any(
                    candidate.startswith("search[")
                    for candidate in normalized_pool
                )
            info["is_action_admissible"] = action_is_available
            info["is_skill_self_loop"] = skill_self_loops[index]
            info["action"] = actions[index]
            info["admissible_actions"] = current_action_pools[index]

        return {
            "text": prompts,
            "image": None,
            "anchor": list(states),
            "skill_anchor": skill_anchors,
            "skill_observation": list(skill_anchors),
            "observation": list(states),
        }, to_numpy(rewards), to_numpy(dones), infos

    def build_text_obs(self, text_obs, infos, init=False, action_pools=None):
        if not init and self.config.env.history_length > 0:
            histories, lengths = self.memory.fetch(
                self.config.env.history_length,
                obs_key="text_obs",
                action_key="action",
            )
        else:
            histories, lengths = [""] * len(text_obs), [0] * len(text_obs)

        prompts = []
        for index, observation in enumerate(text_obs):
            available_actions = (
                action_pools[index]
                if action_pools is not None
                else self.format_avail_actions(infos[index]["available_actions"])
            )
            action_text = "\n".join(f"'{action}'," for action in available_actions)
            task_skill_prompt = (
                WEBSHOP_TASK_SKILL_PROMPT.format(
                    task_skill=TASK_SKILL_JSON_PLACEHOLDER
                )
                if self.task_skill_enabled else ""
            )
            step_skill_prompt = (
                WEBSHOP_STEP_SKILL_PROMPT.format(
                    step_skill=STEP_SKILL_JSON_PLACEHOLDER
                )
                if self.step_skill_enabled else ""
            )
            prompts.append(WEBSHOP_TEMPLATE.format(
                task_skill_prompt=task_skill_prompt,
                step_skill_prompt=step_skill_prompt,
                task_description=self.tasks[index],
                step_count=len(self.memory[index]),
                history_length=lengths[index],
                action_history=histories[index],
                current_step=len(self.memory[index]) + 1,
                current_observation=observation,
                available_actions=action_text,
            ))
        return prompts


def make_envs(config):
    environment_name = config.env.env_name.lower()
    if "alfworld" not in environment_name and "webshop" not in environment_name:
        raise ValueError(
            f"G-Skill supports ALFWorld and WebShop, got {config.env.env_name}"
        )
    if "alfworld" in environment_name:
        import agent_system.environments.env_package.alfworld as alfworld_package

        group_n = config.env.rollout.n if config.env.rollout.n > 0 else 1
        resources_per_worker = OmegaConf.to_container(
            config.env.resources_per_worker,
            resolve=True,
        )
        alf_config_path = os.path.join(
            os.path.dirname(os.path.abspath(alfworld_package.__file__)),
            "configs/config_tw.yaml",
        )
        env_kwargs = {
            "eval_dataset": config.env.alfworld.eval_dataset,
            "eval_all_games": config.env.alfworld.get(
                "eval_all_games", False
            ),
        }
        raw_envs = build_gskill_alfworld_envs(
            alf_config_path,
            config.env.seed,
            config.data.train_batch_size,
            group_n,
            resources_per_worker,
            is_train=True,
            env_kwargs=env_kwargs,
        )
        raw_val_envs = build_gskill_alfworld_envs(
            alf_config_path,
            config.env.seed + 1000,
            config.data.val_batch_size,
            1,
            resources_per_worker,
            is_train=False,
            env_kwargs=env_kwargs,
        )
        envs = GraphAlfWorldEnvironmentManager(
            raw_envs,
            alfworld_projection,
            config,
        )
        val_envs = GraphAlfWorldEnvironmentManager(
            raw_val_envs,
            alfworld_projection,
            config,
        )
    else:
        envs, val_envs = make_graphgpo_envs(config)
    for manager in (envs, val_envs):
        if manager is None:
            continue
        if "webshop" in environment_name:
            manager.__class__ = GSkillWebshopEnvironmentManager
            manager.projection_f = webshop_projection
        else:
            manager.__class__ = GSkillAlfWorldEnvironmentManager
            manager.projection_f = alfworld_projection
        skill_cfg = config.get("g_skill", {})
        manager.task_skill_enabled = bool(
            skill_cfg.get("task_skill", {}).get("enable", False)
        )
        manager.step_skill_enabled = bool(
            skill_cfg.get("step_skill", {}).get("enable", False)
        )
    return envs, val_envs
