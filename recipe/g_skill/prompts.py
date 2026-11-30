# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# --------------------- ALFWorld --------------------- #
TASK_SKILL_JSON_PLACEHOLDER = "__TASK_SKILL_JSON_OBJECT__"
STEP_SKILL_JSON_PLACEHOLDER = "__STEP_SKILL_JSON_ARRAY__"

TASK_SKILL_PROMPT = """Here are shortest graph-derived histories from past task instances: {task_skill}
They are examples, not instructions for the current environment. Use them to
infer useful subgoal order only. Locations and instance ids in a history belong
to its past environment: never assume an object is in the same place now, and
never copy an action just because it appears in a successful history. Ground
every decision in the current observation, your own interaction history, held
items, and the current admissible actions.

"""

STEP_SKILL_PROMPT = """Here are the highest-progress actions observed at similar states from past
task instances: {step_skill}
For each action, helpfulness is the exact change in shortest-path distance to
success in its recorded graph. Each retrieved state has at least one action
with positive helpfulness, and its observed actions are ranked with larger
values first. Before using an example, check that its preconditions and purpose
match the current state. Transfer the
action pattern to the objects, receptacles, locations, and instance ids that
are actually present now. Choose only an action admissible in the current
state. If an example conflicts with current evidence or is irrelevant, ignore
it; do not treat helpfulness as a guarantee in the current environment.

"""

WEBSHOP_TASK_SKILL_PROMPT = """Here are shortest graph-derived histories from past shopping tasks: {task_skill}
They are examples, not instructions for the current shop. Use them to infer a
useful sequence of subgoals such as forming a search query, comparing products,
and selecting required options. Product titles, result positions, identifiers,
prices, and available buttons belong to the past session. Never assume they are
the same now, and never copy an action only because it occurred in a successful
history. Ground every decision in the current shopping instruction, page,
interaction history, and available actions.

"""

WEBSHOP_STEP_SKILL_PROMPT = """Here are the highest-progress actions observed on similar pages from past
WebShop tasks: {step_skill}
For each action, helpfulness is the exact change in shortest-path distance to
successful checkout in its recorded graph. Each retrieved page has at least
one action with positive helpfulness, and its observed actions are ranked with
larger values first. Transfer the action's strategy, not session-specific
product titles, result positions, or search queries. Use an action only when
it is available on the current page and fits the current shopping instruction;
otherwise ignore it.

"""


def format_alfworld_state(observation, location_holding, item_location):
    """Build a whitespace-normalized semantic state without action lists."""
    parts = [
        str(value).strip()
        for value in (observation, location_holding, item_location)
        if value is not None and str(value).strip()
    ]
    return " ".join(parts)


def format_alfworld_tracking(info):
    """Format worker-side location, held-item state, and movement history."""
    items_info = info["items_info"]
    obs_location = info["obs_location"]
    obs_holding = info["obs_holding"]
    item_location = info["item_location"]

    held_states = " ".join(
        state
        for item, states in items_info.items()
        if item in obs_holding
        for state, enabled in states.items()
        if enabled
    )
    holding_suffix = (
        f"({held_states})"
        if held_states
        else "(unprocessed)" if obs_holding != "nothing" else ""
    )

    movement_entries = []
    for item, location in item_location.items():
        item_states = " ".join(
            state for state, enabled in items_info.get(item, {}).items() if enabled
        )
        item_suffix = f"({item_states})" if item_states else "(unprocessed)"
        if location["old_location"] != location["new_location"]:
            movement_entries.append(
                f"{item}{item_suffix} from {location['old_location']} "
                f"move to {location['new_location']};"
            )
        elif item_suffix != "(unprocessed)" and obs_holding != item:
            movement_entries.append(
                f"{item}{item_suffix} from {location['old_location']} "
                f"move to {location['new_location']};"
            )

    location_holding = (
        f"Location: {obs_location}. Items in hand (status): "
        f"{obs_holding}{holding_suffix}."
    )
    item_history = (
        f"History moving list by you: {''.join(movement_entries)}"
        if movement_entries
        else ""
    )
    return location_holding, item_history


ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment.

{task_skill_prompt}{step_skill_prompt}
Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <thought> </thought> tags.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
""".strip()


WEBSHOP_TEMPLATE = """
You are an expert autonomous agent operating in the WebShop e-commerce environment.

{task_skill_prompt}{step_skill_prompt}
Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s).
Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your available actions for the current page are:
[
{available_actions}
]

Now it's your turn to take one action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <thought> </thought> tags.
Once you've finished your reasoning, choose an available action for the current page and present it within <action> </action> tags.
""".strip()
