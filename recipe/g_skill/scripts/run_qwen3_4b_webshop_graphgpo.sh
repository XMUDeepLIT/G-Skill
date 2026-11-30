#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

# Qwen3-4B WebShop experiments start from the shared cold-start SFT checkpoint.
# You can either pass our released HuggingFace checkpoint directly
# (e.g. MODEL_PATH=Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_SFT) or train it locally with
# recipe/g_skill/scripts/run_sft_qwen3_4b_webshop.sh.
export MODEL_PATH="${MODEL_PATH:-${REPO_ROOT}/outputs/sft/qwen3_4b_webshop_sft}"
export MODEL_NAME_TAG="${MODEL_NAME_TAG:-qwen3_4b_2507}"
export G_SKILL_COLD_START_STEPS="${G_SKILL_COLD_START_STEPS:-60}"

exec bash "${SCRIPT_DIR}/run_webshop_common.sh" g-skill-graphgpo \
    "g_skill.cold_start_steps=${G_SKILL_COLD_START_STEPS}" \
    "$@"
