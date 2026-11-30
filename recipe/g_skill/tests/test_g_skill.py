import json

import numpy as np
import pytest

from recipe.g_skill.alfworld_envs import fixed_gamefiles_for_evaluation
from recipe.g_skill.env import (
    GSkillAlfWorldEnvironmentManager,
    GSkillWebshopEnvironmentManager,
    alfworld_projection,
    graphgpo_anchor,
    is_non_mutating_alfworld_transition,
    stabilize_skill_anchor,
    webshop_task_instance_uid,
)
from recipe.g_skill.prompts import (
    ALFWORLD_TEMPLATE,
    STEP_SKILL_JSON_PLACEHOLDER,
    STEP_SKILL_PROMPT,
    TASK_SKILL_JSON_PLACEHOLDER,
    TASK_SKILL_PROMPT,
    WEBSHOP_STEP_SKILL_PROMPT,
    WEBSHOP_TEMPLATE,
)
from recipe.g_skill.projections import webshop_projection
from recipe.g_skill.step_skill import (
    RuleBasedSkillGraph,
    alfworld_task_type,
    normalize_entity_instances,
)
from recipe.g_skill.trajectory_io import TrajectoryRecorder
from recipe.g_skill.rollout import GSkillTrajectoryCollector


def _step(state, action, target, *, uid="source", task="put apple in fridge", valid=True):
    return {
        "anchor_obs": state,
        "text_actions": action,
        "executed_actions": action,
        "next_obs": target,
        "is_action_valid": valid,
        "is_action_admissible": valid,
        "active_masks": True,
        "task_uid": uid,
        "task_description": task,
        "environment_name": "alfworld/AlfredTWEnv",
    }


def test_fixed_gamefiles_cover_validation_manifest_once():
    base_env = type("BaseEnv", (), {"game_files": ["a", "b", "c"]})()
    assert fixed_gamefiles_for_evaluation(
        base_env,
        is_train=False,
        eval_all_games=True,
        env_num=3,
    ) == ["a", "b", "c"]
    assert fixed_gamefiles_for_evaluation(
        base_env,
        is_train=True,
        eval_all_games=True,
        env_num=3,
    ) is None
    assert fixed_gamefiles_for_evaluation(
        base_env,
        is_train=False,
        eval_all_games=False,
        env_num=3,
    ) is None


def test_fixed_gamefiles_reject_wrong_validation_size():
    base_env = type("BaseEnv", (), {"game_files": ["a", "b", "c"]})()
    with pytest.raises(ValueError, match="requires env_num=3, got 2"):
        fixed_gamefiles_for_evaluation(
            base_env,
            is_train=False,
            eval_all_games=True,
            env_num=2,
        )


def _success(uid="source"):
    return [
        _step("start", "go to kitchen 1", "kitchen", uid=uid),
        _step("kitchen", "open fridge 1", "done", uid=uid),
    ]


def test_task_skill_is_derived_from_graph_and_excludes_source_and_exact_task(tmp_path):
    graph = RuleBasedSkillGraph(enabled=True)
    graph.learn_from_trajectories([_success()], [1.0])
    assert graph.retrieve_task("put apple in fridge", task_uid="source") == []
    selection = graph.retrieve_task(
        "put pear in fridge", task_uid="current"
    )[0]
    assert selection.payload == {
        "task": "put apple in fridge",
        "history": "start --go to kitchen--> kitchen --open fridge--> SUCCESS",
    }
    path = tmp_path / "skill_graphs"
    graph.save(str(path))
    files = list(path.glob("*.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text())
    assert saved["task_uid"] == "source"
    assert saved["initial_state"] == 0
    assert saved["version"] == 4
    assert saved["transitions"][0]["action"] == "go to kitchen"
    assert "raw_action" not in saved["transitions"][0]

    assert graph.retrieve_task(
        "  PUT   APPLE in FRIDGE  ", task_uid="current"
    ) == []


def test_failed_trajectory_does_not_create_task_skill():
    graph = RuleBasedSkillGraph(enabled=True)
    graph.learn_from_trajectories([_success()], [0.0])
    assert graph.retrieve_task("put apple in fridge", task_uid="current") == []


def test_graph_evolution_can_be_disabled_after_first_rollout_group():
    graph = RuleBasedSkillGraph(enabled=True, evolution_enabled=False)
    first_path = _success()
    alternate_first_path = [
        _step("start", "go to pantry 1", "pantry"),
        _step("pantry", "go to kitchen 1", "kitchen"),
        _step("kitchen", "open fridge 1", "done"),
    ]
    graph.learn_from_trajectories(
        [first_path, alternate_first_path], [1.0, 1.0]
    )

    transitions_after_first_group = set(graph.transitions)
    graph.learn_from_trajectories(
        [[_step("start", "open fridge 1", "done")]], [1.0]
    )

    assert set(graph.transitions) == transitions_after_first_group
    assert not any(
        graph.states[source] == "start"
        and action == "open fridge"
        and target == "success"
        for source, action, target in graph.transitions
    )


def test_single_trajectory_task_skill_uses_one_shortest_successful_rollout():
    graph = RuleBasedSkillGraph(
        enabled=True,
        task_enabled=True,
        step_enabled=False,
        task_skill_source="single_trajectory",
    )
    longer = [
        _step("start", "search shelf 1", "shelf", uid="source"),
        _step("shelf", "go to kitchen 1", "kitchen", uid="source"),
        _step("kitchen", "open fridge 1", "done", uid="source"),
    ]
    shorter = [
        _step("start", "go to kitchen 1", "kitchen", uid="source"),
        _step("kitchen", "open fridge 1", "done", uid="source"),
    ]

    graph.learn_from_trajectories([longer, shorter], [1.0, 1.0])
    selection = graph.retrieve_task(
        "put pear in fridge", task_uid="current"
    )[0]

    assert selection.payload["history"] == (
        "start --go to kitchen--> kitchen --open fridge--> SUCCESS"
    )
    assert "search shelf" not in selection.payload["history"]
    assert graph.retrieve("start", task="put pear in fridge") == []


def test_skill_graph_filters_actions_outside_admissible_commands():
    graph = RuleBasedSkillGraph(enabled=True)
    trajectory = [
        _step("start", "bad action", "bad state", valid=False),
        _step("bad state", "open fridge 1", "done"),
    ]
    graph.learn_from_trajectories([trajectory], [1.0])

    assert "bad action" not in {
        transition.action for transition in graph.transitions.values()
    }


def test_skill_graph_keeps_admissible_action_with_invalid_output_format():
    graph = RuleBasedSkillGraph(enabled=True)
    step = _step("start", "open fridge 1", "done", valid=False)
    step["is_action_admissible"] = True
    graph.learn_from_trajectories([[step]], [1.0])

    assert {
        transition.action for transition in graph.transitions.values()
    } == {"open fridge"}


def test_success_action_is_kept_even_if_filtered_and_self_looping():
    graph = RuleBasedSkillGraph(enabled=True)
    terminal = _step(
        "at fridge",
        "move apple 1 to fridge 1",
        "at fridge",
        valid=False,
    )
    graph.learn_from_trajectories([[terminal]], [1.0])

    transition = next(iter(graph.transitions.values()))
    assert transition.action == "move apple to fridge"
    assert transition.target == "success"


def test_graph_deduplicates_by_normalized_executed_action():
    graph = RuleBasedSkillGraph(enabled=True)
    first = _step("start", "go to kitchen 1", "kitchen")
    first["text_actions"] = (
        "<thought>first</thought><action>go to kitchen 1</action>"
    )
    second = _step("start", "go to kitchen 2", "kitchen")
    second["text_actions"] = (
        "<thought>second</thought><action>go to kitchen 2</action>"
    )
    graph.learn_from_trajectories([[first], [second]], [0.0, 0.0])

    assert len(graph.transitions) == 1
    assert next(iter(graph.transitions.values())).action == "go to kitchen"


def test_initial_state_uses_persisted_trajectory_vote():
    graph = RuleBasedSkillGraph(enabled=True)
    graph.learn_from_trajectories(
        [
            [_step("rare start", "finish", "done")],
            [_step("common start", "finish", "done")],
            [_step("common start", "finish", "done")],
        ],
        [1.0, 1.0, 1.0],
    )

    selection = graph.retrieve_task(
        "put pear in fridge", task_uid="current"
    )[0]
    assert selection.payload["history"].startswith("common start --finish-->")


def test_step_skill_retrieval_persistence_and_bm25(tmp_path):
    graph = RuleBasedSkillGraph(enabled=True, top_k_states=2)
    successful = _success()
    exploration = [
        _step("start", "examine countertop 1", "start"),
        _step("start", "go to hall 1", "back"),
        _step("back", "go to start 1", "start"),
    ]
    graph.learn_from_trajectories([successful, exploration], [1.0, 0.0])
    payload = graph.format_payload(
        "start", task="put pear in fridge", task_uid="current"
    )
    start = next(item for item in payload if item["observation"] == "start")
    assert start == {
        "task": "put apple in fridge",
        "observation": "start",
        "actions": [
            {"action": "go to kitchen", "helpfulness": 1},
            {"action": "examine countertop", "helpfulness": 0},
            {"action": "go to hall", "helpfulness": -1},
        ],
    }
    assert graph.format_payload(
        "start", task="put apple in fridge", task_uid="source"
    ) == []
    path = tmp_path / "skill_graphs"
    graph.save(str(path))
    restored = RuleBasedSkillGraph(enabled=True, load_path=str(path))
    assert restored.stats() == graph.stats()
    assert restored.format_payload(
        "start", task="put pear in fridge", task_uid="current"
    ) == payload


def test_step_skill_ranks_distance_changes():
    graph = RuleBasedSkillGraph(enabled=True, top_k_states=3)
    successful = _success()
    exploration = [
        _step("start", "examine countertop 1", "start"),
        _step("start", "go to hall 1", "back"),
        _step("back", "go to start 1", "start"),
    ]
    graph.learn_from_trajectories([successful, exploration], [1.0, 0.0])

    payload = graph.format_payload(
        "start", task="put pear in fridge", task_uid="current"
    )
    start = next(item for item in payload if item["observation"] == "start")
    assert start == {
        "task": "put apple in fridge",
        "observation": "start",
        "actions": [
            {"action": "go to kitchen", "helpfulness": 1},
            {"action": "examine countertop", "helpfulness": 0},
            {"action": "go to hall", "helpfulness": -1},
        ],
    }


def test_step_skill_returns_top_three_normalized_actions():
    graph = RuleBasedSkillGraph(
        enabled=True,
        top_k_states=1,
        top_k_actions=3,
    )
    trajectories = [
        [_step("start", action, "done", uid="source")]
        for action in (
            "go to kitchen 1",
            "move apple 1 to table 1",
            "open fridge 1",
            "take apple 1",
        )
    ]
    graph.learn_from_trajectories(trajectories, [1.0] * 4)

    payload = graph.format_payload(
        "start", task="put pear in fridge", task_uid="current"
    )[0]
    assert payload["actions"] == [
        {"action": "take apple", "helpfulness": 1},
        {"action": "open fridge", "helpfulness": 1},
        {"action": "move apple to table", "helpfulness": 1},
    ]


def test_normalized_action_uses_highest_helpfulness():
    graph = RuleBasedSkillGraph(enabled=True)
    successful = [
        _step("start", "go to room 1", "near"),
        _step("near", "finish", "done"),
    ]
    detour = [
        _step("start", "go to room 2", "far"),
        _step("far", "detour", "farther"),
        _step("farther", "return", "near"),
    ]
    graph.learn_from_trajectories([successful, detour], [1.0, 0.0])

    payload = graph.format_payload(
        "start", task="put pear in fridge", task_uid="current"
    )[0]
    assert payload["actions"] == [
        {"action": "go to room", "helpfulness": 1}
    ]


def test_retrieval_is_restricted_to_same_task_family():
    graph = RuleBasedSkillGraph(enabled=True)
    hot = [
        _step(
            "hot start",
            "heat apple 1 with microwave 1",
            "done",
            uid="hot",
            task="put a hot apple in fridge",
        )
    ]
    clean = [
        _step(
            "clean start",
            "clean apple 1 with sinkbasin 1",
            "done",
            uid="clean",
            task="put a clean apple in fridge",
        )
    ]
    graph.learn_from_trajectories([hot, clean], [1.0, 1.0])

    payload = graph.format_payload(
        "start", task="put a hot potato in fridge", task_uid="current"
    )
    assert [item["task"] for item in payload] == [
        "put a hot apple in fridge"
    ]
    assert alfworld_task_type(
        "find two apples and put them in drawer"
    ) == "pick_two"
    assert normalize_entity_instances(
        "take apple 12 from countertop 3"
    ) == "take apple from countertop"


def test_graph_identity_keeps_commands_but_skill_payload_omits_them():
    graph = RuleBasedSkillGraph(enabled=True)
    first = _step("official source", "finish", "official target")
    first.update(
        skill_anchor_obs="source state look,open fridge 1",
        skill_next_obs="target state look",
        skill_observation="source state",
        skill_next_observation="target state",
    )
    graph.learn_from_trajectories([[first]], [1.0])

    payload = graph.format_payload(
        "source state", task="put pear in fridge", task_uid="current"
    )[0]
    assert "look,open fridge 1" in next(iter(graph.states.values()))
    assert payload["observation"] == "source state"
    assert payload["actions"] == [
        {"action": "finish", "helpfulness": 1}
    ]


def test_task_and_step_prompt_sections():
    rendered = ALFWORLD_TEMPLATE.format(
        task_skill_prompt=TASK_SKILL_PROMPT.format(task_skill=TASK_SKILL_JSON_PLACEHOLDER),
        step_skill_prompt=STEP_SKILL_PROMPT.format(step_skill=STEP_SKILL_JSON_PLACEHOLDER),
        task_description="put apple in fridge",
        step_count=0,
        history_length=0,
        action_history="",
        current_step=1,
        current_observation="start",
        admissible_actions="'open fridge 1'",
    )
    assert TASK_SKILL_JSON_PLACEHOLDER in rendered
    assert STEP_SKILL_JSON_PLACEHOLDER in rendered
    assert "shortest graph-derived histories" in rendered
    assert "highest-progress actions" in rendered
    assert "helpfulness is the exact change" in rendered
    assert "<thought> </thought>" in rendered


def test_projection_requires_tags_and_current_action_pool():
    outputs = [
        "<thought>take it</thought><action>take apple 1</action>",
        "<thought>guess</thought><action>open fridge 1</action>",
        "<thought>old</thought><action>take apple 1</action>",
    ]
    actions, valid = alfworld_projection(
        outputs,
        [["take apple 1"], ["take apple 1"], ["open fridge 1"]],
    )
    assert actions[0] == "take apple 1"
    assert valid == [1, 0, 0]


def test_anchor_matches_official_graphgpo_fields_and_command_sorting():
    assert graphgpo_anchor(
        "raw observation",
        "Location: kitchen. Items in hand (status): nothing.",
        "History moving list by you: apple from table move to hand;",
        ["take apple 1", "look", "examine countertop 1"],
    ) == (
        "raw observation Location: kitchen. Items in hand (status): nothing. "
        "History moving list by you: apple from table move to hand; "
        "examine countertop 1,look,take apple 1"
    )


def test_non_mutating_alfworld_transitions_keep_previous_skill_node():
    for observation, action in [
        ("On the counter, you see an apple.", "examine countertop 1"),
        ("You are facing the countertop 1.", "look"),
        ("You are carrying: apple 1", "inventory"),
        ("Available commands are ...", "help"),
        ("Nothing happens.", "open fridge 1"),
        ("Nothing happens.Nothing happens.", "malformed output"),
    ]:
        assert is_non_mutating_alfworld_transition(observation, action)
        assert stabilize_skill_anchor(
            observation, action, "candidate", "previous"
        ) == "previous"

    assert not is_non_mutating_alfworld_transition(
        "You turn on the desklamp 1.", "use desklamp 1"
    )
    assert stabilize_skill_anchor(
        "You turn on the desklamp 1.",
        "use desklamp 1",
        "candidate",
        "previous",
    ) == "candidate"


def test_self_loop_reuses_previous_step_skill_without_retrieval():
    class FakeGraph:
        @staticmethod
        def retrieve_task(task, task_uid=None):
            return []

        @staticmethod
        def retrieve(*args, **kwargs):
            raise AssertionError("self-loop must not retrieve a new Step Skill")

    class FakeEnvs:
        tasks = ["put apple in fridge"]
        task_uids = ["instance-a"]
        pre_skill_observations = ["same state"]

    collector = GSkillTrajectoryCollector.__new__(GSkillTrajectoryCollector)
    collector.skill_graph = FakeGraph()
    collector._contexts = []
    collector._task_payloads = [[]]
    collector._step_payloads = [[{"observation": "same state", "actions": []}]]
    collector._task_similarities = [[]]
    collector._step_similarities = [[0.75]]
    collector._reuse_step_skill = [True]

    model_obs = collector.prepare_rollout_observations(
        {
            "text": [
                "task=" + TASK_SKILL_JSON_PLACEHOLDER
                + ";step=" + STEP_SKILL_JSON_PLACEHOLDER
            ]
        },
        np.array([True]),
        FakeEnvs(),
        True,
    )

    assert collector._step_payloads == [
        [{"observation": "same state", "actions": []}]
    ]
    assert collector._step_similarities == [[0.75]]
    assert '"observation":"same state"' in model_obs["text"][0]


def test_training_cold_start_builds_context_without_retrieving_skills():
    class FakeGraph:
        @staticmethod
        def retrieve_task(*args, **kwargs):
            raise AssertionError("cold start must not retrieve Task Skill")

        @staticmethod
        def retrieve(*args, **kwargs):
            raise AssertionError("cold start must not retrieve Step Skill")

    class FakeEnvs:
        tasks = ["buy a black shirt"]
        task_uids = ["instance-a"]
        pre_skill_observations = ["search page"]

    collector = GSkillTrajectoryCollector.__new__(GSkillTrajectoryCollector)
    collector.skill_graph = FakeGraph()
    collector.cold_start_steps = 60
    collector._train_rollout_count = 59
    collector._contexts = []
    collector._task_payloads = []
    collector._step_payloads = []
    collector._task_similarities = []
    collector._step_similarities = []
    collector._reuse_step_skill = []

    model_obs = collector.prepare_rollout_observations(
        {
            "text": [
                "task=" + TASK_SKILL_JSON_PLACEHOLDER
                + ";step=" + STEP_SKILL_JSON_PLACEHOLDER
            ]
        },
        np.array([True]),
        FakeEnvs(),
        True,
    )

    assert model_obs["text"] == ["task=[];step=[]"]
    assert collector._task_payloads == [[]]
    assert collector._step_payloads == [[]]


def test_oversized_skill_payload_is_not_injected():
    class Selection:
        payload = {"task": "reference", "history": "x" * 100}
        similarity = 0.9

    class FakeGraph:
        @staticmethod
        def retrieve_task(*args, **kwargs):
            return [Selection()]

        @staticmethod
        def retrieve(*args, **kwargs):
            return []

        @staticmethod
        def matches_to_payload(matches):
            return [match.payload for match in matches]

    class FakeTokenizer:
        @staticmethod
        def apply_chat_template(chat, add_generation_prompt, tokenize):
            assert add_generation_prompt and not tokenize
            return "<chat>" + chat[0]["content"]

        @staticmethod
        def __call__(text, return_tensors, add_special_tokens):
            assert return_tensors == "pt" and not add_special_tokens
            return {"input_ids": np.asarray([list(text.encode())])}

    class FakeEnvs:
        tasks = ["buy a black shirt"]
        task_uids = ["instance-a"]
        pre_skill_observations = ["search page"]

    class DataConfig:
        max_prompt_length = 40

    class Config:
        data = DataConfig()

    collector = GSkillTrajectoryCollector.__new__(GSkillTrajectoryCollector)
    collector.config = Config()
    collector.tokenizer = FakeTokenizer()
    collector.skill_graph = FakeGraph()
    collector.cold_start_steps = 0
    collector._train_rollout_count = 0
    collector._contexts = []
    collector._task_payloads = []
    collector._step_payloads = []
    collector._task_similarities = []
    collector._step_similarities = []
    collector._reuse_step_skill = []

    model_obs = collector.prepare_rollout_observations(
        {
            "text": [
                "task=" + TASK_SKILL_JSON_PLACEHOLDER
                + ";step=" + STEP_SKILL_JSON_PLACEHOLDER
            ]
        },
        np.array([True]),
        FakeEnvs(),
        True,
    )

    assert model_obs["text"] == ["task=[];step=[]"]
    assert collector._task_payloads == [[]]
    assert collector._task_similarities == [[]]


def test_persistent_graph_prefers_stabilized_skill_anchors():
    graph = RuleBasedSkillGraph(enabled=True)
    step = _step("official before", "examine countertop 1", "official after")
    step["skill_anchor_obs"] = "stable state"
    step["skill_next_obs"] = "stable state"
    step["skill_observation"] = "short state"
    step["skill_next_observation"] = "short state"
    graph.learn_from_trajectories([[step]], [0.0])

    assert set(graph.states.values()) == {"stable state"}
    assert set(graph.observations.values()) == {"short state"}


def test_alfworld_reset_initializes_tasks_before_extraction():
    class FakeEnvs:
        get_admissible_commands = [["look"]]

        @staticmethod
        def reset():
            return ["Welcome. Your task is to: put apple in fridge"], None, [
                {"extra.gamefile": "/tmp/game.z8"}
            ]

    class FakeMemory:
        @staticmethod
        def reset(batch_size):
            assert batch_size == 1

    manager = GSkillAlfWorldEnvironmentManager.__new__(GSkillAlfWorldEnvironmentManager)
    manager.envs = FakeEnvs()
    manager.memory = FakeMemory()
    manager.get_location_holding = lambda infos: (["kitchen"], [""])
    manager.build_text_obs = lambda states, commands, init=False: list(states)

    observation, _ = manager.reset(kwargs=None)

    assert manager.tasks == ["put apple in fridge"]
    assert observation["anchor"] == [
        "Welcome. Your task is to: put apple in fridge kitchen  look"
    ]
    assert observation["skill_observation"] == ["Welcome. kitchen"]


def test_webshop_manager_exposes_g_skill_state_and_action_metadata():
    class FakeEnvs:
        @staticmethod
        def reset():
            return [
                "WebShop [SEP] Instruction: [SEP] red running shoe size 7 [SEP] Search"
            ], [{
                "available_actions": {
                    "has_search_bar": True,
                    "clickables": ["Back to Search"],
                }
            }]

        @staticmethod
        def step(actions):
            assert actions == ["search[red running shoe size 7]"]
            return ["Results [SEP] Shoe 123"], [0.0], [False], [{
                "available_actions": {
                    "has_search_bar": False,
                    "clickables": ["Shoe 123"],
                },
                "won": False,
                "task_score": 0.0,
            }]

    class FakeMemory:
        def reset(self, batch_size):
            self.rows = [[] for _ in range(batch_size)]

        def store(self, values):
            for index, (observation, action) in enumerate(zip(
                values["text_obs"], values["action"]
            )):
                self.rows[index].append((observation, action))

        def __getitem__(self, index):
            return self.rows[index]

    class EnvConfig:
        history_length = 0

    class Config:
        env = EnvConfig()

    manager = GSkillWebshopEnvironmentManager.__new__(
        GSkillWebshopEnvironmentManager
    )
    manager.envs = FakeEnvs()
    manager.memory = FakeMemory()
    manager.config = Config()
    manager.projection_f = webshop_projection
    manager.task_skill_enabled = True
    manager.step_skill_enabled = True

    observation, _ = manager.reset(kwargs=None)
    assert manager.task_uids == [
        webshop_task_instance_uid("red running shoe size 7")
    ]
    assert "WebShop e-commerce environment" in observation["text"][0]
    assert TASK_SKILL_JSON_PLACEHOLDER in observation["text"][0]
    assert STEP_SKILL_JSON_PLACEHOLDER in observation["text"][0]

    next_observation, _, _, infos = manager.step([
        "<thought>search precisely</thought>"
        "<action>search[red running shoe size 7]</action>"
    ])
    assert infos[0]["is_action_valid"]
    assert infos[0]["is_action_admissible"]
    assert infos[0]["action"] == "search[red running shoe size 7]"
    assert infos[0]["admissible_actions"] == [
        "search[<your query>]", "click[Back to Search]"
    ]
    assert next_observation["skill_observation"] == ["Results [SEP] Shoe 123"]


def test_webshop_repeated_search_click_is_blocked_for_only_the_next_step():
    pools = [
        ["click[Search]", "click[Back to Search]"],
        ["click[Search]", "click[Item 1]"],
    ]

    filtered = GSkillWebshopEnvironmentManager._filter_repeated_search_clicks(
        pools,
        [True, False],
    )

    assert filtered == [
        ["click[Back to Search]"],
        ["click[Search]", "click[Item 1]"],
    ]
    assert pools[0][0] == "click[Search]"


def test_webshop_graph_preserves_product_numbers_and_retrieves_across_tasks():
    graph = RuleBasedSkillGraph(
        enabled=True,
        environment_name="webshop/WebAgentTextEnv",
    )
    first = _step(
        "search page",
        "search[red running shoe size 7]",
        "results with Shoe 123",
        uid="shopping-task-a",
        task="buy two red running shoes size 7",
    )
    second = _step(
        "results with Shoe 123",
        "click[Shoe 123]",
        "done",
        uid="shopping-task-a",
        task="buy two red running shoes size 7",
    )
    graph.learn_from_trajectories([[first, second]], [10.0])

    selection = graph.retrieve_task(
        "find one blue walking shoe size 8",
        task_uid="shopping-task-b",
    )[0]
    assert "search[red running shoe size 7]" in selection.payload["history"]
    assert "click[shoe 123]" in selection.payload["history"]


def test_webshop_step_prompt_explains_checkout_distance():
    assert "successful checkout" in WEBSHOP_STEP_SKILL_PROMPT
    assert "{step_skill}" in WEBSHOP_STEP_SKILL_PROMPT
    assert "{available_actions}" in WEBSHOP_TEMPLATE


def test_trajectory_record_contains_prompts_actions_and_retrievals(tmp_path):
    recorder = TrajectoryRecorder(str(tmp_path / "trajectories"))
    step = _step("anchor", "open fridge 1", "next", uid="instance-a")
    step.update(
        observation="at fridge",
        admissible_actions=["open fridge 1", "look"],
        task_skill=[
            {
                "task": "put apple in fridge",
                "history": "start --open fridge 1--> SUCCESS",
            }
        ],
        step_skill=[
            {
                "task": "put apple in fridge",
                "observation": "at fridge",
                "history": "at fridge --open fridge--> SUCCESS",
            }
        ],
        task_skill_similarities=[0.91],
        step_skill_similarities=[0.87],
        prompt_tokens=1234,
        llm_input="full prompt",
        llm_output="<thought>x</thought><action>open fridge 1</action>",
        rewards=1.0,
    )

    paths = recorder.record_batch(
        trajectories=[[step]],
        episode_rewards=[1.0],
        episode_lengths=[1],
        trajectory_ids=["trajectory-1"],
        tool_callings=[0],
        split="train",
        rollout_step=7,
    )

    assert paths == [
        str(
            tmp_path
            / "trajectories/train/7/instance-a/trajectory-1.json"
        )
    ]
    payload = json.loads((tmp_path / "trajectories/train/7/instance-a/trajectory-1.json").read_text())
    recorded_step = payload["steps"][0]
    assert payload["episode_reward"] == 1.0
    assert recorded_step["llm_input"] == "full prompt"
    assert recorded_step["prompt_tokens"] == 1234
    assert recorded_step["admissible_actions"] == ["open fridge 1", "look"]
    assert recorded_step["retrieved_task_skill_similarities"] == [0.91]
    assert recorded_step["retrieved_step_skill_similarities"] == [0.87]


def test_rollout_completion_records_supplied_step_and_split(tmp_path):
    collector = GSkillTrajectoryCollector.__new__(GSkillTrajectoryCollector)
    collector.trajectory_recorder = TrajectoryRecorder(str(tmp_path / "trajectories"))

    collector.record_rollout_trajectories(
        trajectories=[[_step("start", "look", "next", uid="instance-a")]],
        episode_rewards=np.array([0.0]),
        episode_lengths=np.array([1.0]),
        trajectory_ids=np.array(["trajectory-2"], dtype=object),
        tool_callings=np.array([0.0]),
        split="validation",
        rollout_step=11,
    )

    path = tmp_path / "trajectories/validation/11/instance-a/trajectory-2.json"
    assert path.exists()
    assert json.loads(path.read_text())["rollout_step"] == 11


def test_skill_graph_loads_from_tar_gz_archive(tmp_path):
    import tarfile

    source = RuleBasedSkillGraph(enabled=True)
    source.learn_from_trajectories(
        [[_step("at desk", "take apple 1 from desk 1", "holding apple", uid="task-tar-1")]],
        [10.0],
    )
    saved_dir = tmp_path / "skill_graphs"
    source.save(str(saved_dir))

    archive_dir = tmp_path / "bundled_repo"
    archive_dir.mkdir()
    archive_path = archive_dir / "skill_graphs.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        tar.add(saved_dir, arcname="skill_graphs")

    from_archive = RuleBasedSkillGraph(enabled=True)
    from_archive.load(str(archive_path))
    assert from_archive.stats() == source.stats()
    assert from_archive.retrieve_task("put apple in fridge", task_uid="other") == (
        source.retrieve_task("put apple in fridge", task_uid="other")
    )

    from_parent = RuleBasedSkillGraph(enabled=True)
    from_parent.load(str(archive_dir))
    assert from_parent.stats() == source.stats()
