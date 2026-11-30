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

from typing import List
import re


EXCLUDED_ALFWORLD_ACTIONS = frozenset({"help", "inventory", "look"})
WEBSHOP_ACTION_PATTERN = re.compile(r"^(search|click)\[(.+)\]$")


def is_alfworld_action_allowed(action: str) -> bool:
    return str(action).strip().lower() not in EXCLUDED_ALFWORLD_ACTIONS


def filter_alfworld_action_pool(action_pool: List[str]) -> List[str]:
    """Return task-progressing ALFWorld actions allowed by this recipe."""
    return [
        candidate
        for candidate in action_pool
        if is_alfworld_action_allowed(candidate)
    ]


def is_webshop_action_allowed(action: str) -> bool:
    """Return whether an action has a non-empty WebShop action payload."""
    return WEBSHOP_ACTION_PATTERN.fullmatch(
        str(action).strip().lower()
    ) is not None


def is_retrieval_action_allowed(
    action: str, environment_name: str = ""
) -> bool:
    """Route retrieval-memory action checks without changing ALFWorld rules."""
    if "webshop" in str(environment_name).lower():
        return is_webshop_action_allowed(action)
    return is_alfworld_action_allowed(action)


def _webshop_action_is_currently_available(
    action: str, action_pool: List[str]
) -> bool:
    normalized = str(action).strip().lower()
    if normalized.startswith("search["):
        return any(
            str(candidate).strip().lower().startswith("search[")
            for candidate in action_pool
        )
    return normalized in {
        str(candidate).strip().lower() for candidate in action_pool
    }


def alfworld_projection(actions: List[str], action_pools: List[List[str]]):
    """Project ALFWorld actions and reject commands outside the action pool."""
    projected_actions = []
    valids = [0] * len(actions)
    for index, (output, action_pool) in enumerate(zip(actions, action_pools)):
        original = str(output)
        lowered = original.lower()
        start_tag = "<action>"
        end_tag = "</action>"
        start_index = lowered.find(start_tag)
        end_index = lowered.find(end_tag)
        if start_index == -1 or end_index == -1:
            projected_actions.append(lowered[-30:])
            continue
        action = lowered[
            start_index + len(start_tag):end_index
        ].strip()
        projected_actions.append(action)
        valids[index] = 1

        if "<thought>" not in original or "</thought>" not in original:
            valids[index] = 0
        if re.search(r"[\u4e00-\u9fff]", original):
            valids[index] = 0
        normalized_action_pool = {
            str(candidate).strip().lower() for candidate in action_pool
        }
        if action not in normalized_action_pool:
            valids[index] = 0

    return projected_actions, valids


def webshop_projection(actions: List[str], action_pools: List[List[str]]):
    """Parse WebShop actions and validate them against the current page."""
    projected_actions = []
    valids = [0] * len(actions)
    for index, (output, action_pool) in enumerate(zip(actions, action_pools)):
        original = str(output)
        lowered = original.lower()
        start_tag = "<action>"
        end_tag = "</action>"
        start_index = lowered.find(start_tag)
        end_index = lowered.find(end_tag)
        if start_index == -1 or end_index == -1 or end_index < start_index:
            projected_actions.append(lowered[-30:])
            continue

        action = lowered[start_index + len(start_tag):end_index].strip()
        projected_actions.append(action)
        valids[index] = 1
        if "<thought>" not in original or "</thought>" not in original:
            valids[index] = 0
        if re.search(r"[\u4e00-\u9fff]", original):
            valids[index] = 0
        if not is_webshop_action_allowed(action):
            valids[index] = 0
        elif not _webshop_action_is_currently_available(action, action_pool):
            valids[index] = 0

    return projected_actions, valids
