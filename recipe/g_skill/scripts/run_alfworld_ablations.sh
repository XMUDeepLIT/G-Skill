#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <single_trajectory|wo_task_skill|wo_step_skill|wo_graph_evolution|random_retrieval> [Hydra overrides ...]" >&2
    exit 2
fi

VARIANT="$1"
shift

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}"
export MODEL_NAME_TAG="${MODEL_NAME_TAG:-qwen2_5_3b}"

EXTRA_OVERRIDES=()
case "${VARIANT}" in
    single_trajectory)
        export EXPERIMENT_NAME_OVERRIDE="g_skill_grpo_single_trajectory_${MODEL_NAME_TAG}_alfworld"
        EXTRA_OVERRIDES+=(
            "g_skill.task_skill.source=single_trajectory"
            "g_skill.step_skill.enable=False"
        )
        ;;
    wo_task_skill)
        export EXPERIMENT_NAME_OVERRIDE="g_skill_grpo_wo_task_skill_${MODEL_NAME_TAG}_alfworld"
        EXTRA_OVERRIDES+=(
            "g_skill.task_skill.enable=False"
        )
        ;;
    wo_step_skill)
        export EXPERIMENT_NAME_OVERRIDE="g_skill_grpo_wo_step_skill_${MODEL_NAME_TAG}_alfworld"
        EXTRA_OVERRIDES+=(
            "g_skill.step_skill.enable=False"
        )
        ;;
    wo_graph_evolution)
        export EXPERIMENT_NAME_OVERRIDE="g_skill_grpo_wo_graph_evolution_${MODEL_NAME_TAG}_alfworld"
        EXTRA_OVERRIDES+=(
            "g_skill.graph.evolution_enabled=False"
        )
        ;;
    random_retrieval)
        export EXPERIMENT_NAME_OVERRIDE="g_skill_grpo_random_retrieval_${MODEL_NAME_TAG}_alfworld"
        EXTRA_OVERRIDES+=(
            "g_skill.task_skill.retrieval_mode=random"
            "g_skill.step_skill.retrieval_mode=random"
        )
        ;;
    *)
        echo "Unknown ablation variant: ${VARIANT}" >&2
        exit 2
        ;;
esac

exec bash "${SCRIPT_DIR}/run_alfworld_common.sh" g-skill-grpo \
    "${EXTRA_OVERRIDES[@]}" \
    "$@"
