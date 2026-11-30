#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}"
export MODEL_NAME_TAG="${MODEL_NAME_TAG:-qwen3_4b_2507}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
export G_SKILL_COLD_START_STEPS="${G_SKILL_COLD_START_STEPS:-0}"

exec bash "${SCRIPT_DIR}/run_alfworld_common.sh" g-skill-graphgpo \
    "g_skill.cold_start_steps=${G_SKILL_COLD_START_STEPS}" \
    "$@"
