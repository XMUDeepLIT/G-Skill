#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}"
export MODEL_NAME_TAG="${MODEL_NAME_TAG:-qwen2_5_3b}"
export G_SKILL_COLD_START_STEPS="${G_SKILL_COLD_START_STEPS:-0}"

exec bash "${SCRIPT_DIR}/run_webshop_common.sh" g-skill-graphgpo \
    "g_skill.cold_start_steps=${G_SKILL_COLD_START_STEPS}" \
    "$@"
