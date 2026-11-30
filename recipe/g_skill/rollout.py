"""GraphGPO rollout hooks for BM25 task and step skills."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import torch

from recipe.GraphGPO.rollout_loop import TrajectoryCollector as GraphTrajectoryCollector
from recipe.GraphGPO.utils import to_list_of_dict, torch_to_numpy
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

from .prompts import STEP_SKILL_JSON_PLACEHOLDER, TASK_SKILL_JSON_PLACEHOLDER
from .step_skill import RuleBasedSkillGraph
from .trajectory_io import TrajectoryRecorder, experiment_output_dir


def _output_root(config) -> Path:
    return Path(experiment_output_dir(config))


class GSkillTrajectoryCollector(GraphTrajectoryCollector):
    def __init__(self, config, tokenizer, processor=None):
        super().__init__(config, tokenizer, processor)
        cfg = config.get("g_skill", {})
        graph_cfg = dict(cfg.get("graph", {}))
        task_cfg = dict(cfg.get("task_skill", {}))
        step_cfg = dict(cfg.get("step_skill", {}))
        task_enabled = bool(task_cfg.get("enable", False))
        step_enabled = bool(step_cfg.get("enable", False))
        self.cold_start_steps = max(0, int(cfg.get("cold_start_steps", 0)))
        self.skill_graph = RuleBasedSkillGraph(
            enabled=task_enabled or step_enabled,
            task_enabled=task_enabled,
            step_enabled=step_enabled,
            task_skill_source=task_cfg.get("source", "graph"),
            task_retrieval_mode=task_cfg.get("retrieval_mode", "bm25"),
            step_retrieval_mode=step_cfg.get("retrieval_mode", "bm25"),
            retrieval_seed=config.env.seed,
            task_top_k=task_cfg.get("top_k", 1),
            top_k_states=step_cfg.get("top_k_states", 2),
            top_k_actions=step_cfg.get("top_k_actions", 3),
            task_similarity_weight=step_cfg.get(
                "task_similarity_weight", 0.5
            ),
            observation_similarity_weight=step_cfg.get(
                "observation_similarity_weight", 0.5
            ),
            environment_name=config.env.env_name,
            evolution_enabled=graph_cfg.get("evolution_enabled", True),
        )

        output_root = _output_root(config)
        self.graph_save_path = Path(
            graph_cfg.get("save_path") or output_root / "skill_graphs"
        )
        configured_load_path = graph_cfg.get("load_path")
        graph_load_path = Path(configured_load_path or self.graph_save_path)
        if self.skill_graph.enabled and configured_load_path:
            if not (graph_load_path.is_dir() or graph_load_path.is_file()):
                raise ValueError(
                    f"g_skill.graph.load_path must be a directory or .tar.gz archive: "
                    f"{graph_load_path}"
                )
            self.skill_graph.load(str(graph_load_path))
        elif self.skill_graph.enabled and (
            graph_load_path.is_dir() or graph_load_path.is_file()
        ):
            self.skill_graph.load(str(graph_load_path))
        self.trajectory_recorder = TrajectoryRecorder.from_config(config)

        self._contexts = []
        self._task_payloads = []
        self._step_payloads = []
        self._task_similarities = []
        self._step_similarities = []
        self._reuse_step_skill = []
        self._is_train = True
        trajectory_root = Path(self.trajectory_recorder.output_dir)
        rollout_indices = []
        for split in ("train", "validation"):
            split_root = trajectory_root / split
            if split_root.is_dir():
                rollout_indices.extend(
                    int(path.name)
                    for path in split_root.iterdir()
                    if path.is_dir() and path.name.isdigit()
                )
        train_root = trajectory_root / "train"
        self._rollout_index = max(rollout_indices, default=-1) + 1
        self._train_rollout_count = (
            sum(
                path.is_dir() and path.name.isdigit()
                for path in train_root.iterdir()
            )
            if train_root.is_dir()
            else 0
        )

    def _decode_llm_inputs(self, batch):
        decoded = []
        for input_ids, attention_mask in zip(
            batch.batch["input_ids"], batch.batch["attention_mask"]
        ):
            ids = input_ids.detach().cpu().tolist()
            mask = attention_mask.detach().cpu().tolist()
            active_ids = [token_id for token_id, keep in zip(ids, mask) if keep]
            decoded.append(self.tokenizer.decode(active_ids, skip_special_tokens=False))
        return decoded

    def _decode_llm_outputs(self, responses):
        decoded = []
        pad_token_id = self.tokenizer.pad_token_id
        for response in responses:
            ids = response.detach().cpu().tolist()
            if pad_token_id is not None:
                while ids and ids[-1] == pad_token_id:
                    ids.pop()
            decoded.append(self.tokenizer.decode(ids, skip_special_tokens=False))
        return decoded

    def preprocess_batch(self, gen_batch, obs):
        batch = super().preprocess_batch(gen_batch=gen_batch, obs=obs)
        batch.non_tensor_batch["prompt_tokens"] = (
            batch.batch["attention_mask"].sum(dim=-1).detach().cpu().numpy()
        )
        batch.non_tensor_batch["llm_input"] = np.array(
            self._decode_llm_inputs(batch), dtype=object
        )
        return batch

    def _environment_context(self, envs, batch_size):
        tasks = list(getattr(envs, "tasks", [""] * batch_size))
        states = list(
            getattr(
                envs,
                "pre_skill_observations",
                getattr(
                    envs,
                    "pre_skill_anchor_obs",
                    getattr(envs, "pre_anchor_obs", [""] * batch_size),
                ),
            )
        )
        task_uids = list(getattr(envs, "task_uids", [""] * batch_size))
        return [
            {"task": str(tasks[i]), "state": str(states[i]), "task_uid": str(task_uids[i])}
            for i in range(batch_size)
        ]

    @staticmethod
    def _render_skill_payloads(prompt, task_payload, step_payload):
        task_json = json.dumps(
            task_payload, ensure_ascii=False, separators=(",", ":")
        )
        step_json = json.dumps(
            step_payload, ensure_ascii=False, separators=(",", ":")
        )
        return (
            str(prompt)
            .replace(TASK_SKILL_JSON_PLACEHOLDER, task_json)
            .replace(STEP_SKILL_JSON_PLACEHOLDER, step_json)
        )

    def _fits_prompt_budget(self, prompt):
        """Check the exact post-chat-template length used by rollout inference."""
        tokenizer = getattr(self, "tokenizer", None)
        config = getattr(self, "config", None)
        if tokenizer is None or config is None:
            return True
        max_length = int(config.data.max_prompt_length)
        rendered_prompt = tokenizer.apply_chat_template(
            [{"content": str(prompt), "role": "user"}],
            add_generation_prompt=True,
            tokenize=False,
        )
        encoded = tokenizer(
            rendered_prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )
        return int(encoded["input_ids"].shape[-1]) <= max_length

    def prepare_rollout_observations(self, obs, active_masks, envs, is_train):
        texts = list(obs.get("text") or [])
        previous_step_payloads = self._step_payloads
        previous_step_similarities = self._step_similarities
        reuse_step_skill = self._reuse_step_skill
        self._contexts = self._environment_context(envs, len(texts))
        self._task_payloads, self._step_payloads = [], []
        self._task_similarities, self._step_similarities = [], []
        enriched = []
        task_cache, step_cache = {}, {}
        cold_start_active = bool(is_train) and (
            getattr(self, "_train_rollout_count", 0)
            < getattr(self, "cold_start_steps", 0)
        )

        for index, prompt in enumerate(texts):
            context = self._contexts[index]
            if not bool(active_masks[index]) or cold_start_active:
                task_payload, step_payload = [], []
                task_similarities, step_similarities = [], []
            else:
                task_key = (context["task_uid"], context["task"])
                if task_key not in task_cache:
                    selections = self.skill_graph.retrieve_task(
                        context["task"], task_uid=context["task_uid"]
                    )
                    task_cache[task_key] = (
                        [selection.payload for selection in selections],
                        [float(selection.similarity) for selection in selections],
                    )
                task_payload, task_similarities = task_cache[task_key]

                if (
                    index < len(reuse_step_skill)
                    and bool(reuse_step_skill[index])
                    and index < len(previous_step_payloads)
                    and index < len(previous_step_similarities)
                ):
                    step_payload = previous_step_payloads[index]
                    step_similarities = previous_step_similarities[index]
                else:
                    step_key = task_key + (context["state"],)
                    if step_key not in step_cache:
                        matches = self.skill_graph.retrieve(
                            context["state"],
                            task=context["task"],
                            task_uid=context["task_uid"],
                        )
                        step_cache[step_key] = (
                            self.skill_graph.matches_to_payload(matches),
                            [float(match.similarity) for match in matches],
                        )
                    step_payload, step_similarities = step_cache[step_key]

            enriched_prompt = self._render_skill_payloads(
                prompt, task_payload, step_payload
            )
            if not self._fits_prompt_budget(enriched_prompt):
                task_payload, step_payload = [], []
                task_similarities, step_similarities = [], []
                enriched_prompt = self._render_skill_payloads(prompt, [], [])

            self._task_payloads.append(task_payload)
            self._step_payloads.append(step_payload)
            self._task_similarities.append(task_similarities)
            self._step_similarities.append(step_similarities)
            enriched.append(enriched_prompt)

        model_obs = dict(obs)
        model_obs["text"] = enriched
        return model_obs

    @staticmethod
    def _object_array(values):
        result = np.empty(len(values), dtype=object)
        for index, value in enumerate(values):
            result[index] = value
        return result

    def enrich_rollout_step(self, batch, obs, next_obs, infos, envs, active_masks, is_train):
        size = len(self._contexts)
        observations = obs.get("observation")
        if observations is None:
            observations = obs.get("anchor")
        if observations is None:
            observations = [""] * size
        batch.non_tensor_batch["task_description"] = np.array(
            [item["task"] for item in self._contexts], dtype=object
        )
        batch.non_tensor_batch["task_uid"] = np.array(
            [item["task_uid"] for item in self._contexts], dtype=object
        )
        batch.non_tensor_batch["environment_name"] = np.array(
            [self.config.env.env_name] * size, dtype=object
        )
        batch.non_tensor_batch["task_skill"] = self._object_array(self._task_payloads)
        batch.non_tensor_batch["step_skill"] = self._object_array(self._step_payloads)
        batch.non_tensor_batch["task_skill_similarities"] = self._object_array(self._task_similarities)
        batch.non_tensor_batch["step_skill_similarities"] = self._object_array(self._step_similarities)
        batch.non_tensor_batch["executed_actions"] = np.array(
            [str(info.get("action", "")) for info in infos], dtype=object
        )
        batch.non_tensor_batch["is_action_admissible"] = np.array(
            [
                bool(info.get("is_action_admissible", True))
                for info in infos
            ],
            dtype=bool,
        )
        self._reuse_step_skill = [
            bool(info.get("is_skill_self_loop", False))
            for info in infos
        ]
        batch.non_tensor_batch["is_skill_self_loop"] = np.array(
            self._reuse_step_skill, dtype=bool
        )
        skill_anchors = obs.get("skill_anchor", obs.get("anchor"))
        next_skill_anchors = next_obs.get(
            "skill_anchor", next_obs.get("anchor")
        )
        skill_observations = obs.get(
            "skill_observation", skill_anchors
        )
        next_skill_observations = next_obs.get(
            "skill_observation", next_skill_anchors
        )
        batch.non_tensor_batch["skill_anchor_obs"] = self._object_array(
            list(skill_anchors)
        )
        batch.non_tensor_batch["skill_next_obs"] = self._object_array(
            list(next_skill_anchors)
        )
        batch.non_tensor_batch["skill_observation"] = self._object_array(
            list(skill_observations)
        )
        batch.non_tensor_batch["skill_next_observation"] = self._object_array(
            list(next_skill_observations)
        )
        batch.non_tensor_batch["admissible_actions"] = self._object_array(
            [list(info.get("admissible_actions", [])) for info in infos]
        )
        batch.non_tensor_batch["observation"] = np.array(
            [str(item) for item in observations], dtype=object
        )
        batch.non_tensor_batch["llm_output"] = np.array(
            self._decode_llm_outputs(batch.batch["responses"]), dtype=object
        )
        return batch

    def vanilla_multi_turn_loop(self, gen_batch, actor_rollout_wg, envs):
        """Collect one G-Skill rollout without changing the GraphGPO collector."""
        batch_size = len(gen_batch.batch)
        obs, infos = envs.reset(
            kwargs=gen_batch.non_tensor_batch.pop("env_kwargs", None)
        )
        # Keep benchmark identity metadata out of the policy prompt while
        # carrying it through every trajectory row for paired evaluation.
        episode_tasks = list(getattr(envs, "tasks", [""] * len(infos)))
        episode_instance_ids = []
        episode_task_types = []
        alfworld_task_types = (
            "pick_and_place_simple",
            "pick_clean_then_place_in_recep",
            "pick_cool_then_place_in_recep",
            "look_at_obj_in_light",
            "pick_heat_then_place_in_recep",
            "pick_two_obj_and_place",
        )
        for episode_index, info in enumerate(infos):
            gamefile = info.get("extra.gamefile")
            if gamefile:
                gamefile = str(gamefile)
                instance_id = f"alfworld:{episode_index}:{gamefile}"
                task_type = next(
                    (name for name in alfworld_task_types if name in gamefile),
                    "unknown",
                )
            elif info.get("session_id") is not None:
                instance_id = f"webshop:{int(info['session_id'])}"
                task_type = "webshop"
            else:
                instance_id = "unknown"
                task_type = "unknown"
            episode_instance_ids.append(instance_id)
            episode_task_types.append(task_type)
        self._contexts = []
        self._task_payloads = []
        self._step_payloads = []
        self._task_similarities = []
        self._step_similarities = []
        self._reuse_step_skill = []
        observation_count = (
            len(obs["text"]) if obs["text"] is not None else len(obs["image"])
        )
        assert batch_size == observation_count

        if self.config.env.rollout.n > 0:
            group_ids = []
            for index in range(batch_size):
                if index % self.config.env.rollout.n == 0:
                    group_id = str(uuid.uuid4())
                group_ids.append(group_id)
            group_ids = np.array(group_ids, dtype=object)
        else:
            group_id = str(uuid.uuid4())
            group_ids = np.array([group_id] * batch_size, dtype=object)

        done = np.zeros(batch_size, dtype=bool)
        trajectory_ids = np.array(
            [str(uuid.uuid4()) for _ in range(batch_size)], dtype=object
        )
        trajectories = [[] for _ in range(batch_size)]
        all_infos = [[] for _ in range(batch_size)]
        episode_lengths = np.zeros(batch_size, dtype=np.float32)
        episode_rewards = np.zeros(batch_size, dtype=np.float32)
        tool_callings = np.zeros(batch_size, dtype=np.float32)

        for _ in range(self.config.env.max_steps):
            active_masks = np.logical_not(done)
            model_obs = self.prepare_rollout_observations(
                obs, active_masks, envs, self._is_train
            )
            batch = self.preprocess_batch(gen_batch=gen_batch, obs=model_obs)

            batch_keys = ["input_ids", "attention_mask", "position_ids"]
            non_tensor_keys = ["raw_prompt_ids"]
            for key in ("multi_modal_data", "raw_prompt", "tools_kwargs"):
                if key in batch.non_tensor_batch:
                    non_tensor_keys.append(key)
            batch_input = batch.pop(
                batch_keys=batch_keys,
                non_tensor_batch_keys=non_tensor_keys,
            )
            batch_input.meta_info = gen_batch.meta_info
            padded, pad_size = pad_dataproto_to_divisor(
                batch_input, actor_rollout_wg.world_size
            )
            output = unpad_dataproto(
                actor_rollout_wg.generate_sequences(padded), pad_size=pad_size
            )

            batch.non_tensor_batch["uid"] = group_ids
            batch.non_tensor_batch["traj_uid"] = trajectory_ids
            batch.non_tensor_batch["eval_instance_id"] = np.asarray(
                episode_instance_ids, dtype=object
            )
            batch.non_tensor_batch["eval_task_type"] = np.asarray(
                episode_task_types, dtype=object
            )
            batch.non_tensor_batch["eval_task"] = np.asarray(
                episode_tasks, dtype=object
            )
            batch = batch.union(output)
            text_actions = self.tokenizer.batch_decode(
                batch.batch["responses"], skip_special_tokens=True
            )
            next_obs, rewards, dones, infos = envs.step(text_actions)

            if len(rewards.shape) == 2:
                rewards = rewards.squeeze(1)
            if len(dones.shape) == 2:
                dones = dones.squeeze(1)
            if "is_action_valid" in infos[0]:
                batch.non_tensor_batch["is_action_valid"] = np.array(
                    [info["is_action_valid"] for info in infos], dtype=bool
                )
            else:
                batch.non_tensor_batch["is_action_valid"] = np.ones(
                    batch_size, dtype=bool
                )
            if "tool_calling" in infos[0]:
                tool_callings[active_masks] += np.array(
                    [info["tool_calling"] for info in infos], dtype=np.float32
                )[active_masks]

            rewards_array = torch_to_numpy(rewards)
            episode_rewards[active_masks] += rewards_array[active_masks]
            episode_lengths[active_masks] += 1
            batch.non_tensor_batch["rewards"] = torch_to_numpy(
                rewards, is_object=True
            )
            batch.non_tensor_batch["active_masks"] = torch_to_numpy(
                active_masks, is_object=True
            )
            batch.non_tensor_batch["text_actions"] = np.array(
                text_actions, dtype=object
            )
            next_anchors = next_obs.get("anchor")
            batch.non_tensor_batch["next_obs"] = (
                torch_to_numpy(next_anchors, is_object=True)
                if isinstance(next_anchors, torch.Tensor)
                else next_anchors
            )
            batch = self.enrich_rollout_step(
                batch,
                obs,
                next_obs,
                infos,
                envs,
                active_masks,
                self._is_train,
            )

            step_batch = to_list_of_dict(batch)
            for index in range(batch_size):
                trajectories[index].append(step_batch[index])
                all_infos[index].append(infos[index])
            done = np.logical_or(done, dones)
            obs = next_obs
            if done.all():
                break

        success = envs.success_evaluator(
            total_infos=all_infos,
            total_batch_list=trajectories,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
        )
        # GraphGPO keeps aggregate success metrics in each step.  G-Skill also
        # needs the episode-aligned values so paired evaluation can persist one
        # correct success label per benchmark instance without changing the
        # upstream GraphGPO recipe.
        for episode_index, trajectory in enumerate(trajectories):
            for step in trajectory:
                for key, values in success.items():
                    if len(values) == batch_size:
                        step[f"episode_{key}"] = values[episode_index]
        split = "train" if self._is_train else "validation"
        self.record_rollout_trajectories(
            trajectories,
            episode_rewards,
            episode_lengths,
            trajectory_ids,
            tool_callings,
            split,
            self._rollout_index,
        )
        self.on_rollout_complete(
            trajectories,
            episode_rewards,
            envs,
            self._is_train,
        )
        self._rollout_index += 1
        return (
            trajectories,
            episode_rewards,
            episode_lengths,
            success,
            trajectory_ids,
            tool_callings,
        )

    def multi_turn_loop(self, gen_batch, actor_rollout_wg, envs, is_train=True):
        self._is_train = bool(is_train)
        return super().multi_turn_loop(
            gen_batch=gen_batch,
            actor_rollout_wg=actor_rollout_wg,
            envs=envs,
            is_train=is_train,
        )

    def record_rollout_trajectories(
        self,
        trajectories,
        episode_rewards,
        episode_lengths,
        trajectory_ids,
        tool_callings,
        split,
        rollout_step,
    ):
        paths = self.trajectory_recorder.record_batch(
            trajectories=trajectories,
            episode_rewards=episode_rewards,
            episode_lengths=episode_lengths,
            trajectory_ids=trajectory_ids,
            tool_callings=tool_callings,
            split=split,
            rollout_step=rollout_step,
        )
        if paths:
            step_dir = os.path.commonpath([os.path.dirname(path) for path in paths])
            print(f"[G-Skill] saved {len(paths)} trajectories to {step_dir}")

    def on_rollout_complete(
        self,
        trajectories,
        episode_rewards,
        envs,
        is_train,
        **kwargs,
    ):
        if not is_train:
            return
        if self.skill_graph.enabled:
            self.skill_graph.learn_from_trajectories(
                trajectories, episode_rewards
            )
            self.skill_graph.save(str(self.graph_save_path))
            print(f"[G-Skill] graph memory updated: {self.skill_graph.stats()}")
        self._train_rollout_count = getattr(self, "_train_rollout_count", 0) + 1
