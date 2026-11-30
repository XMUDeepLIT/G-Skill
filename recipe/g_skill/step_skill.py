"""Graph-derived task paths and helpful step actions."""

from __future__ import annotations

import json
import hashlib
import math
import os
import random
import re
import tarfile
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from recipe.g_skill.retrieval import (
    TaskSkillSelection,
    _BM25Index,
    _as_bool,
    _text,
)


GRAPH_SUCCESS_STATE = "success"
TASK_SKILL_SOURCES = frozenset({"graph", "single_trajectory"})
RETRIEVAL_MODES = frozenset({"bm25", "random"})
ENTITY_INSTANCE_PATTERN = re.compile(r"\b([a-z][a-z0-9_-]*)\s+\d+\b", re.IGNORECASE)


def _state_key(state: Any, task_uid: str) -> str:
    return f"{task_uid}\x1f{str(state)}"


def normalize_entity_instances(value: Any) -> str:
    """Remove ALFWorld object/receptacle instance ids from retrieval text."""
    return _text(ENTITY_INSTANCE_PATTERN.sub(r"\1", str(value)))


def alfworld_task_type(value: Any) -> str:
    """Map an ALFWorld instruction to one of its six task families."""
    task = _text(value).lower()
    if re.search(r"\b(two|2)\b", task):
        return "pick_two"
    if re.search(r"\b(clean|wash|washed|rinse|rinsed)\w*\b", task):
        return "clean_then_place"
    if re.search(r"\b(heat|heated|hot|warm|warmed)\w*\b", task):
        return "heat_then_place"
    if re.search(r"\b(cool|cooled|cold|chill|chilled)\w*\b", task):
        return "cool_then_place"
    if re.search(r"\b(look at|examine)\b", task):
        return "look_at"
    return "pick_and_place"


def _action(value: Any) -> str:
    return normalize_entity_instances(value).lower()


def _environment_task_type(value: Any, environment_name: str) -> str:
    if "webshop" in str(environment_name).lower():
        return "webshop"
    return alfworld_task_type(value)


def _normalize_retrieval_text(value: Any, environment_name: str) -> str:
    if "webshop" in str(environment_name).lower():
        return _text(value)
    return normalize_entity_instances(value)


def _normalize_action(value: Any, environment_name: str) -> str:
    if "webshop" in str(environment_name).lower():
        return " ".join(str(value).strip().lower().split())
    return _action(value)


def _normalized_task_identity(value: Any, environment_name: str) -> str:
    """Canonical identity used only to reject exact-task retrieval."""
    return _normalize_retrieval_text(value, environment_name).casefold()


def _skill_state(step: Mapping[str, Any], skill_key: str, fallback_key: str):
    state = step.get(skill_key)
    return step.get(fallback_key) if state is None else state


def _normalized_scores(
    index: _BM25Index,
    query: str,
) -> Dict[str, float]:
    scores, query_self_score = index.score_with_query_document(query)
    denominator = max(query_self_score, max(scores.values(), default=0.0))
    if denominator <= 0:
        return {}
    return {key: score / denominator for key, score in scores.items()}


@dataclass(frozen=True)
class StateTransition:
    source: str
    action: str
    target: str


@dataclass(frozen=True)
class RankedStepAction:
    action: str
    helpfulness: int


@dataclass(frozen=True)
class StepStateMatch:
    task: str
    observation: str
    similarity: float
    actions: Tuple[RankedStepAction, ...] = ()


class RuleBasedSkillGraph:
    """One graph per task instance, shared by task and step skill views."""

    def __init__(
        self,
        enabled: bool = False,
        task_enabled: Optional[bool] = None,
        step_enabled: Optional[bool] = None,
        task_skill_source: str = "graph",
        task_retrieval_mode: str = "bm25",
        step_retrieval_mode: str = "bm25",
        retrieval_seed: int = 0,
        task_top_k: int = 1,
        top_k_states: int = 2,
        top_k_actions: int = 3,
        task_similarity_weight: float = 0.5,
        observation_similarity_weight: float = 0.5,
        environment_name: str = "alfworld",
        evolution_enabled: bool = True,
        load_path: Optional[str] = None,
    ) -> None:
        task_weight = float(task_similarity_weight)
        observation_weight = float(observation_similarity_weight)
        if (
            task_weight < 0
            or observation_weight < 0
            or task_weight + observation_weight <= 0
        ):
            raise ValueError(
                "Similarity weights must be non-negative and not both zero"
            )
        weight_sum = task_weight + observation_weight
        normalized_task_source = str(task_skill_source).strip().lower()
        if normalized_task_source not in TASK_SKILL_SOURCES:
            raise ValueError(
                f"Unsupported task skill source {task_skill_source!r}; "
                f"expected one of {sorted(TASK_SKILL_SOURCES)}"
            )
        normalized_task_retrieval = str(task_retrieval_mode).strip().lower()
        normalized_step_retrieval = str(step_retrieval_mode).strip().lower()
        for label, mode in (
            ("task", normalized_task_retrieval),
            ("step", normalized_step_retrieval),
        ):
            if mode not in RETRIEVAL_MODES:
                raise ValueError(
                    f"Unsupported {label} retrieval mode {mode!r}; "
                    f"expected one of {sorted(RETRIEVAL_MODES)}"
                )
        self.enabled = bool(enabled)
        self.task_enabled = (
            self.enabled if task_enabled is None else bool(task_enabled)
        )
        self.step_enabled = (
            self.enabled if step_enabled is None else bool(step_enabled)
        )
        self.task_skill_source = normalized_task_source
        self.task_retrieval_mode = normalized_task_retrieval
        self.step_retrieval_mode = normalized_step_retrieval
        self._retrieval_rng = random.Random(int(retrieval_seed))
        self.task_top_k = max(1, int(task_top_k))
        self.top_k_states = max(1, int(top_k_states))
        self.top_k_actions = max(1, int(top_k_actions))
        self.task_similarity_weight = task_weight / weight_sum
        self.observation_similarity_weight = observation_weight / weight_sum
        self.environment_name = str(environment_name)
        self.evolution_enabled = bool(evolution_enabled)

        self.states: Dict[str, str] = {}
        self.observations: Dict[str, str] = {}
        self.tasks: Dict[str, str] = {}
        self.initial_states: Dict[str, str] = {}
        self.initial_state_counts: Dict[str, int] = defaultdict(int)
        self.state_uids: Dict[str, str] = {}
        self.transitions: Dict[Tuple[str, str, str], StateTransition] = {}
        self.outgoing: Dict[str, List[StateTransition]] = defaultdict(list)
        self.distances: Dict[str, int] = {GRAPH_SUCCESS_STATE: 0}
        self.shortest_paths: Dict[str, str] = {}
        self.single_trajectory_paths: Dict[str, str] = {}
        self.single_trajectory_lengths: Dict[str, int] = {}
        self.rankings: Dict[str, List[RankedStepAction]] = {}
        self.retrieval_states: List[str] = []
        self.task_indices: Dict[str, _BM25Index] = {}
        self.observation_indices: Dict[str, _BM25Index] = {}
        self._dirty_task_uids: set[str] = set()
        if load_path:
            self.load(str(load_path))

    @classmethod
    def from_config(
        cls, config: Optional[Mapping[str, Any]]
    ) -> "RuleBasedSkillGraph":
        cfg = config or {}
        return cls(
            enabled=cfg.get("enable", False),
            task_skill_source=cfg.get("task_skill_source", "graph"),
            task_retrieval_mode=cfg.get("task_retrieval_mode", "bm25"),
            step_retrieval_mode=cfg.get("step_retrieval_mode", "bm25"),
            retrieval_seed=cfg.get("retrieval_seed", 0),
            top_k_states=cfg.get("top_k_states", 2),
            top_k_actions=cfg.get("top_k_actions", 3),
            task_similarity_weight=cfg.get("task_similarity_weight", 0.5),
            observation_similarity_weight=cfg.get(
                "observation_similarity_weight", 0.5
            ),
            load_path=cfg.get("load_path"),
        )

    def learn_from_trajectories(
        self,
        trajectories: Iterable[List[Mapping[str, Any]]],
        episode_rewards: Iterable[float],
    ) -> None:
        if not self.enabled:
            return

        # The graph-evolution ablation fixes each task graph after the first
        # rollout group.  Snapshotting here still lets all rollouts for a new
        # task in the current group contribute to its initial graph.
        fixed_task_uids = set(self.tasks) if not self.evolution_enabled else set()

        for trajectory, episode_reward in zip(trajectories, episode_rewards):
            active_steps = [
                step
                for step in trajectory
                if _as_bool(step.get("active_masks", True))
            ]
            if not active_steps:
                continue
            first_step = active_steps[0]
            task_uid = str(
                first_step.get(
                    "task_uid",
                    first_step.get("gamefile", first_step.get("uid", "")),
                )
            ).strip()
            task = _text(
                first_step.get(
                    "task_description", first_step.get("task", "")
                )
            )
            if not task_uid or not task:
                continue
            if task_uid in fixed_task_uids:
                continue
            self.tasks[task_uid] = task
            initial_observation = _skill_state(
                first_step, "skill_anchor_obs", "anchor_obs"
            )
            if initial_observation is not None:
                initial_state = _state_key(initial_observation, task_uid)
                initial_display = _skill_state(
                    first_step, "skill_observation", "skill_anchor_obs"
                )
                if initial_display is None:
                    initial_display = initial_observation
                self.states.setdefault(initial_state, _text(initial_observation))
                self.observations.setdefault(
                    initial_state,
                    _text(initial_display),
                )
                self.state_uids[initial_state] = task_uid
                self.initial_state_counts[initial_state] += 1
                current_initial = self.initial_states.get(task_uid)
                if (
                    current_initial is None
                    or self.initial_state_counts[initial_state]
                    > self.initial_state_counts[current_initial]
                ):
                    self.initial_states[task_uid] = initial_state
            self._dirty_task_uids.add(task_uid)

            success = float(episode_reward) > 0
            final_active_index = len(active_steps) - 1
            transition_indices = [
                index
                for index, step in enumerate(active_steps)
                if (
                    _skill_state(step, "skill_anchor_obs", "anchor_obs")
                    is not None
                    and _skill_state(step, "skill_next_obs", "next_obs")
                    is not None
                    and (
                        _as_bool(
                            step.get(
                                "is_action_admissible",
                                step.get("is_action_valid", True),
                            )
                        )
                        or (success and index == final_active_index)
                    )
                )
            ]

            if success and transition_indices:
                parts: List[str] = []
                for index in transition_indices:
                    step = active_steps[index]
                    source_raw = _skill_state(
                        step, "skill_anchor_obs", "anchor_obs"
                    )
                    source_observation = _skill_state(
                        step, "skill_observation", "skill_anchor_obs"
                    )
                    if source_observation is None:
                        source_observation = source_raw
                    if not parts:
                        parts.append(_text(source_observation))
                    action = _normalize_action(
                        step.get(
                            "executed_actions", step.get("text_actions", "")
                        ),
                        self.environment_name,
                    )
                    target_observation = _skill_state(
                        step, "skill_next_observation", "skill_next_obs"
                    )
                    if target_observation is None:
                        target_observation = _skill_state(
                            step, "skill_next_obs", "next_obs"
                        )
                    target = (
                        "SUCCESS"
                        if index == final_active_index
                        else _text(target_observation)
                    )
                    parts.append(f"--{action}--> {target}")
                history = " ".join(parts)
                path_length = len(transition_indices)
                current = self.single_trajectory_paths.get(task_uid)
                current_length = self.single_trajectory_lengths.get(task_uid)
                if (
                    current is None
                    or current_length is None
                    or (path_length, history) < (current_length, current)
                ):
                    self.single_trajectory_paths[task_uid] = history
                    self.single_trajectory_lengths[task_uid] = path_length

            for index, step in enumerate(active_steps):
                if index not in transition_indices:
                    continue
                source_raw = _skill_state(
                    step, "skill_anchor_obs", "anchor_obs"
                )
                target_raw = _skill_state(
                    step, "skill_next_obs", "next_obs"
                )
                source_observation = _skill_state(
                    step, "skill_observation", "skill_anchor_obs"
                )
                target_observation = _skill_state(
                    step, "skill_next_observation", "skill_next_obs"
                )
                if source_observation is None:
                    source_observation = source_raw
                if target_observation is None:
                    target_observation = target_raw
                source = _state_key(source_raw, task_uid)
                target = (
                    GRAPH_SUCCESS_STATE
                    if success and index == final_active_index
                    else _state_key(target_raw, task_uid)
                )
                action = _normalize_action(
                    step.get("executed_actions", step.get("text_actions", "")),
                    self.environment_name,
                )

                self.states.setdefault(source, _text(source_raw))
                self.observations.setdefault(
                    source, _text(source_observation)
                )
                self.state_uids[source] = task_uid
                if target != GRAPH_SUCCESS_STATE:
                    self.states.setdefault(target, _text(target_raw))
                    self.observations.setdefault(
                        target, _text(target_observation)
                    )
                    self.state_uids[target] = task_uid
                key = (source, action, target)
                if key not in self.transitions:
                    transition = StateTransition(source, action, target)
                    self.transitions[key] = transition
                    self.outgoing[source].append(transition)

        self._rebuild()

    def retrieve_task(
        self,
        task: Any,
        task_uid: Any = None,
    ) -> List[TaskSkillSelection]:
        """Retrieve graph-derived initial-state-to-success histories."""
        if not self.task_enabled:
            return []
        query = _text("" if task is None else task)
        query_identity = _normalized_task_identity(
            query, self.environment_name
        )
        query_task_type = _environment_task_type(query, self.environment_name)
        excluded_uid = "" if task_uid is None else str(task_uid).strip()
        task_scores = _normalized_scores(
            self.task_indices.get(query_task_type, _BM25Index({})),
            _normalize_retrieval_text(query, self.environment_name),
        )
        candidates = []
        for candidate_uid in self.tasks:
            initial_state = self.initial_states.get(candidate_uid)
            if self.task_skill_source == "single_trajectory":
                history = self.single_trajectory_paths.get(candidate_uid, "")
                path_length = self.single_trajectory_lengths.get(
                    candidate_uid, math.inf
                )
            else:
                history = self.shortest_paths.get(initial_state, "")
                path_length = self.distances.get(initial_state, math.inf)
            if (
                candidate_uid == excluded_uid
                or not history
                or _normalized_task_identity(
                    self.tasks[candidate_uid], self.environment_name
                )
                == query_identity
                or _environment_task_type(
                    self.tasks[candidate_uid], self.environment_name
                ) != query_task_type
            ):
                continue
            candidates.append(
                (
                    -task_scores.get(candidate_uid, 0.0),
                    path_length,
                    candidate_uid,
                    history,
                )
            )
        if self.task_retrieval_mode == "random":
            self._retrieval_rng.shuffle(candidates)
        else:
            candidates.sort()
        return [
            TaskSkillSelection(
                skill_id=candidate_uid,
                payload={
                    "task": self.tasks[candidate_uid],
                    "history": history,
                },
                similarity=-negative_similarity,
            )
            for negative_similarity, _, candidate_uid, history in candidates[
                : self.task_top_k
            ]
        ]

    def _rebuild(self) -> None:
        reverse: Dict[str, set[str]] = defaultdict(set)
        for transition in self.transitions.values():
            reverse[transition.target].add(transition.source)
        distances = {GRAPH_SUCCESS_STATE: 0}
        queue = deque([GRAPH_SUCCESS_STATE])
        while queue:
            target = queue.popleft()
            for source in reverse.get(target, ()):
                candidate = distances[target] + 1
                if source not in distances or candidate < distances[source]:
                    distances[source] = candidate
                    queue.append(source)
        self.distances = distances
        self.shortest_paths = {
            state: self._shortest_path_to_success(state) for state in self.states
        }
        self.rankings = {
            state: self._rank_actions(state) for state in self.states
        }
        self.retrieval_states = [
            state
            for state in self.states
            if any(
                action.helpfulness > 0
                for action in self.rankings[state]
            )
        ]
        retrieval_uids = {
            self.state_uids[state] for state in self.retrieval_states
        }
        task_retrieval_uids = (
            set(self.single_trajectory_paths)
            if self.task_skill_source == "single_trajectory"
            else retrieval_uids
        )
        task_types = {
            _environment_task_type(self.tasks[uid], self.environment_name)
            for uid in task_retrieval_uids | retrieval_uids
        }
        self.task_indices = {
            task_type: _BM25Index(
                {
                    uid: _normalize_retrieval_text(
                        self.tasks[uid], self.environment_name
                    )
                    for uid in task_retrieval_uids
                    if _environment_task_type(
                        self.tasks[uid], self.environment_name
                    ) == task_type
                }
            )
            for task_type in task_types
        }
        self.observation_indices = {
            task_type: _BM25Index(
                {
                    state: _normalize_retrieval_text(
                        self.observations[state], self.environment_name
                    )
                    for state in self.retrieval_states
                    if _environment_task_type(
                        self.tasks[self.state_uids[state]], self.environment_name
                    ) == task_type
                }
            )
            for task_type in task_types
        }

    def _shortest_path_to_success(self, state: str) -> str:
        """Format one deterministic shortest path like a task-skill history."""
        if state not in self.distances:
            return ""

        parts = [self.observations[state]]
        current = state
        while current != GRAPH_SUCCESS_STATE:
            current_distance = self.distances.get(current)
            candidates = [
                transition
                for transition in self.outgoing.get(current, ())
                if self.distances.get(transition.target) == current_distance - 1
            ]
            if not candidates:
                return ""
            transition = min(
                candidates,
                key=lambda item: (item.action, item.target),
            )
            target = (
                "SUCCESS"
                if transition.target == GRAPH_SUCCESS_STATE
                else self.observations[transition.target]
            )
            parts.append(f"--{transition.action}--> {target}")
            current = transition.target
        return " ".join(parts)

    def _rank_actions(self, state: str) -> List[RankedStepAction]:
        """Rank observed actions by exact shortest-distance improvement."""
        source_distance = self.distances.get(state)
        if source_distance is None:
            return []
        best_by_action: Dict[str, int] = {}
        for transition in self.outgoing.get(state, ()):
            target_distance = self.distances.get(transition.target)
            if target_distance is None:
                continue
            helpfulness = source_distance - target_distance
            best_by_action[transition.action] = max(
                helpfulness,
                best_by_action.get(transition.action, -math.inf),
            )
        ranked = [
            RankedStepAction(action, int(helpfulness))
            for action, helpfulness in best_by_action.items()
        ]
        ranked.sort(
            key=lambda item: (item.helpfulness, item.action), reverse=True
        )
        return ranked

    def retrieve(
        self,
        state: Any,
        task: Any = None,
        task_uid: Any = None,
    ) -> List[StepStateMatch]:
        if not self.step_enabled or not self.retrieval_states:
            return []
        query_task = _text("" if task is None else task)
        query_task_type = _environment_task_type(
            query_task, self.environment_name
        )
        normalized_query_task = _normalize_retrieval_text(
            query_task, self.environment_name
        )
        query_identity = _normalized_task_identity(
            query_task, self.environment_name
        )
        query_observation = _normalize_retrieval_text(
            state, self.environment_name
        )
        excluded_uid = "" if task_uid is None else str(task_uid).strip()
        task_scores = _normalized_scores(
            self.task_indices.get(query_task_type, _BM25Index({})),
            normalized_query_task,
        )
        observation_scores = _normalized_scores(
            self.observation_indices.get(
                query_task_type, _BM25Index({})
            ),
            query_observation,
        )

        candidates = []
        for candidate_state in self.retrieval_states:
            candidate_uid = self.state_uids[candidate_state]
            if (
                candidate_uid == excluded_uid
                or _normalized_task_identity(
                    self.tasks[candidate_uid], self.environment_name
                )
                == query_identity
                or _environment_task_type(
                    self.tasks[candidate_uid], self.environment_name
                ) != query_task_type
            ):
                continue
            task_similarity = task_scores.get(candidate_uid, 0.0)
            observation_similarity = observation_scores.get(
                candidate_state, 0.0
            )
            similarity = (
                self.task_similarity_weight * task_similarity
                + self.observation_similarity_weight * observation_similarity
            )
            candidates.append((-similarity, candidate_state))
        if self.step_retrieval_mode == "random":
            self._retrieval_rng.shuffle(candidates)
        else:
            candidates.sort()

        matches = []
        for negative_similarity, candidate_state in candidates[
            : self.top_k_states
        ]:
            candidate_uid = self.state_uids[candidate_state]
            matches.append(
                StepStateMatch(
                    task=self.tasks[candidate_uid],
                    observation=self.observations[candidate_state],
                    similarity=-negative_similarity,
                    actions=tuple(self.rankings[candidate_state]),
                )
            )
        return matches

    def format_payload(
        self,
        state: Any,
        task: Any = None,
        task_uid: Any = None,
    ) -> List[Dict[str, Any]]:
        return self.matches_to_payload(
            self.retrieve(state, task=task, task_uid=task_uid)
        )

    def matches_to_payload(
        self,
        matches: Iterable[StepStateMatch],
    ) -> List[Dict[str, Any]]:
        return [
            {
                "task": match.task,
                "observation": match.observation,
                "actions": [
                    {
                        "action": action.action,
                        "helpfulness": action.helpfulness,
                    }
                    for action in match.actions
                ][: self.top_k_actions],
            }
            for match in matches
        ]

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        for task_uid in sorted(self._dirty_task_uids):
            task = self.tasks[task_uid]
            state_keys = [
                state
                for state in self.states
                if self.state_uids.get(state) == task_uid
            ]
            state_ids = {state: index for index, state in enumerate(state_keys)}
            payload = {
                "version": 4,
                "task_uid": task_uid,
                "task": task,
                "single_trajectory_history": self.single_trajectory_paths.get(
                    task_uid
                ),
                "single_trajectory_length": self.single_trajectory_lengths.get(
                    task_uid
                ),
                "initial_state": state_ids.get(self.initial_states.get(task_uid)),
                "states": [
                    {
                        "id": state_ids[state],
                        "anchor": self.states[state],
                        "observation": self.observations[state],
                        "initial_count": self.initial_state_counts[state],
                    }
                    for state in state_keys
                ],
                "transitions": [
                    {
                        "source": state_ids[transition.source],
                        "action": transition.action,
                        "target": (
                            GRAPH_SUCCESS_STATE
                            if transition.target == GRAPH_SUCCESS_STATE
                            else state_ids[transition.target]
                        ),
                    }
                    for transition in self.transitions.values()
                    if self.state_uids.get(transition.source) == task_uid
                ],
            }
            filename = hashlib.sha256(task_uid.encode("utf-8")).hexdigest()[:16]
            graph_path = os.path.join(path, f"{filename}.json")
            temporary_path = graph_path + ".tmp"
            with open(temporary_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(temporary_path, graph_path)
        self._dirty_task_uids.clear()

    def _iter_saved_graphs(self, path: str) -> Iterable[Tuple[str, Dict[str, Any]]]:
        if os.path.isfile(path) and tarfile.is_tarfile(path):
            with tarfile.open(path, "r:*") as archive:
                members = sorted(
                    (
                        member
                        for member in archive.getmembers()
                        if member.isfile() and member.name.endswith(".json")
                    ),
                    key=lambda member: member.name,
                )
                for member in members:
                    extracted = archive.extractfile(member)
                    if extracted is None:
                        continue
                    yield f"{path}:{member.name}", json.loads(
                        extracted.read().decode("utf-8")
                    )
            return

        if not os.path.isdir(path):
            raise ValueError(
                f"Skill graph path must be a directory or .tar.gz archive: {path}"
            )

        json_files = sorted(
            filename for filename in os.listdir(path) if filename.endswith(".json")
        )
        if not json_files:
            bundled_archive = os.path.join(path, "skill_graphs.tar.gz")
            if os.path.isfile(bundled_archive) and tarfile.is_tarfile(bundled_archive):
                yield from self._iter_saved_graphs(bundled_archive)
                return

        for filename in json_files:
            graph_path = os.path.join(path, filename)
            with open(graph_path, "r", encoding="utf-8") as handle:
                yield graph_path, json.load(handle)

    def load(self, path: str) -> None:
        self.states = {}
        self.observations = {}
        self.tasks = {}
        self.initial_states = {}
        self.initial_state_counts = defaultdict(int)
        self.state_uids = {}
        self.transitions = {}
        self.outgoing = defaultdict(list)
        self.single_trajectory_paths = {}
        self.single_trajectory_lengths = {}
        self._dirty_task_uids = set()

        for graph_path, graph in self._iter_saved_graphs(path):
            if graph.get("version") != 4:
                raise ValueError(
                    f"Unsupported G-Skill graph version in {graph_path}: "
                    f"{graph.get('version')!r}"
                )
            task_uid = str(graph["task_uid"])
            self.tasks[task_uid] = str(graph["task"])
            single_history = graph.get("single_trajectory_history")
            single_length = graph.get("single_trajectory_length")
            if single_history and single_length is not None:
                self.single_trajectory_paths[task_uid] = str(single_history)
                self.single_trajectory_lengths[task_uid] = int(single_length)
            state_ids = {}
            for node in graph["states"]:
                state = _state_key(node["anchor"], task_uid)
                self.states[state] = str(node["anchor"])
                self.observations[state] = str(node["observation"])
                self.state_uids[state] = task_uid
                self.initial_state_counts[state] = int(node["initial_count"])
                state_ids[node["id"]] = state
            initial_state_id = graph.get("initial_state")
            if initial_state_id is not None:
                self.initial_states[task_uid] = state_ids[initial_state_id]
            for raw_transition in graph["transitions"]:
                source = state_ids[raw_transition["source"]]
                target = (
                    GRAPH_SUCCESS_STATE
                    if raw_transition["target"] == GRAPH_SUCCESS_STATE
                    else state_ids[raw_transition["target"]]
                )
                transition = StateTransition(
                    source=source,
                    action=str(raw_transition["action"]),
                    target=target,
                )
                key = (source, transition.action, target)
                self.transitions[key] = transition
                self.outgoing[source].append(transition)
        self._rebuild()

    def stats(self) -> Dict[str, int]:
        return {
            "task_instances": len(self.tasks),
            "states": len(self.states),
            "transitions": len(self.transitions),
            "retrievable_states": len(self.retrieval_states),
            "single_trajectory_task_skills": len(
                self.single_trajectory_paths
            ),
        }
