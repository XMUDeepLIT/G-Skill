#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <grpo|graphgpo|g-skill-grpo|g-skill-graphgpo> [Hydra overrides ...]" >&2
    exit 2
fi

METHOD="$1"
shift

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-python}"
MODEL_NAME_TAG="${MODEL_NAME_TAG:-qwen2_5_3b}"
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-3B-Instruct}"

case "${METHOD}" in
    grpo)
        MODULE="verl.trainer.main_ppo"
        ADV_ESTIMATOR="grpo"
        EXPERIMENT_NAME="grpo_${MODEL_NAME_TAG}_webshop"
        DEFAULT_VAL_BEFORE_TRAIN="True"
        DEFAULT_MAX_PROMPT_LENGTH="5120"
        ;;
    graphgpo)
        MODULE="recipe.GraphGPO.main_graphgpo"
        ADV_ESTIMATOR="graphgpo"
        EXPERIMENT_NAME="graphgpo_${MODEL_NAME_TAG}_webshop"
        DEFAULT_VAL_BEFORE_TRAIN="False"
        DEFAULT_MAX_PROMPT_LENGTH="5120"
        ;;
    g-skill-grpo)
        MODULE="recipe.g_skill.main_g_skill"
        ADV_ESTIMATOR="grpo"
        EXPERIMENT_NAME="g_skill_grpo_${MODEL_NAME_TAG}_webshop"
        DEFAULT_VAL_BEFORE_TRAIN="False"
        DEFAULT_MAX_PROMPT_LENGTH="8192"
        ;;
    g-skill-graphgpo)
        MODULE="recipe.g_skill.main_g_skill"
        ADV_ESTIMATOR="graphgpo"
        EXPERIMENT_NAME="g_skill_graphgpo_${MODEL_NAME_TAG}_webshop"
        DEFAULT_VAL_BEFORE_TRAIN="False"
        DEFAULT_MAX_PROMPT_LENGTH="8192"
        ;;
    *)
        echo "Unknown method: ${METHOD}" >&2
        exit 2
        ;;
esac

EXPERIMENT_NAME="${EXPERIMENT_NAME_OVERRIDE:-${EXPERIMENT_NAME}}"

WEBSHOP_OBSERVATION_MODE_OVERRIDE="env.webshop.observation_mode=text_rich"
if [[ "${METHOD}" == "grpo" ]]; then
    WEBSHOP_OBSERVATION_MODE_OVERRIDE="+env.webshop.observation_mode=text_rich"
fi

export PYTHONPATH="${REPO_ROOT}/agent_system/environments/env_package/webshop/webshop:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/verl-agent/text}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
unset PYTORCH_CUDA_ALLOC_CONF  # vLLM CuMemAllocator rejects expandable_segments.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1

DEBUG_SMOKE="${DEBUG_SMOKE:-0}"
if [[ "${DEBUG_SMOKE}" == "1" ]]; then
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-2}"
    VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-2}"
    GROUP_SIZE="${GROUP_SIZE:-2}"
    MAX_STEPS="${MAX_STEPS:-3}"
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-${DEFAULT_MAX_PROMPT_LENGTH}}"
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-256}"
    PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-4}"
    PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-2}"
    LOG_PROB_MICRO_BATCH_SIZE="${LOG_PROB_MICRO_BATCH_SIZE:-4}"
    TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
    TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-1}"
    SAVE_FREQ="${SAVE_FREQ:--1}"
    TEST_FREQ="${TEST_FREQ:--1}"
    VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-${DEFAULT_VAL_BEFORE_TRAIN}}"
    TRAIN_LOGGERS="${TRAIN_LOGGERS:-[console]}"
    EXPERIMENT_NAME="${EXPERIMENT_NAME}_smoke"
    RAY_NUM_CPUS="${RAY_NUM_CPUS:-8}"
else
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
    VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-64}"
    GROUP_SIZE="${GROUP_SIZE:-8}"
    MAX_STEPS="${MAX_STEPS:-15}"
    MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-${DEFAULT_MAX_PROMPT_LENGTH}}"
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
    PPO_MINI_BATCH_SIZE="${PPO_MINI_BATCH_SIZE:-64}"
    PPO_MICRO_BATCH_SIZE="${PPO_MICRO_BATCH_SIZE:-2}"
    LOG_PROB_MICRO_BATCH_SIZE="${LOG_PROB_MICRO_BATCH_SIZE:-8}"
    TOTAL_EPOCHS="${TOTAL_EPOCHS:-140}"
    TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-null}"
    SAVE_FREQ="${SAVE_FREQ:-20}"
    TEST_FREQ="${TEST_FREQ:-5}"
    VAL_BEFORE_TRAIN="${VAL_BEFORE_TRAIN:-${DEFAULT_VAL_BEFORE_TRAIN}}"
    TRAIN_LOGGERS="${TRAIN_LOGGERS:-[console]}"
    RAY_NUM_CPUS="${RAY_NUM_CPUS:-32}"
fi

N_GPUS="${N_GPUS:-4}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.50}"
ENV_CPUS_PER_WORKER="${ENV_CPUS_PER_WORKER:-0.1}"
RESUME_MODE="${RESUME_MODE:-disable}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${OUTPUT_ROOT}/${EXPERIMENT_NAME}/ckpt}"

mkdir -p "${CHECKPOINT_DIR}"
cd "${REPO_ROOT}"

if [[ ! -s "${DATA_DIR}/train.parquet" || ! -s "${DATA_DIR}/test.parquet" ]]; then
    "${PYTHON}" -m examples.data_preprocess.prepare \
        --mode text \
        --local_dir "$(dirname "${DATA_DIR}")" \
        --train_data_size 16 \
        --val_data_size 64
fi

COMMON_OVERRIDES=(
    "algorithm.adv_estimator=${ADV_ESTIMATOR}"
    "algorithm.use_kl_in_reward=False"
    "data.train_files=${DATA_DIR}/train.parquet"
    "data.val_files=${DATA_DIR}/test.parquet"
    "data.train_batch_size=${TRAIN_BATCH_SIZE}"
    "data.val_batch_size=${VAL_BATCH_SIZE}"
    "data.max_prompt_length=${MAX_PROMPT_LENGTH}"
    "data.max_response_length=${MAX_RESPONSE_LENGTH}"
    "data.filter_overlong_prompts=True"
    "data.truncation=error"
    "data.return_raw_chat=True"
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    "actor_rollout_ref.actor.optim.lr=1e-6"
    "actor_rollout_ref.model.use_remove_padding=True"
    "actor_rollout_ref.model.enable_gradient_checkpointing=True"
    "actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}"
    "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE}"
    "actor_rollout_ref.actor.use_kl_loss=True"
    "actor_rollout_ref.actor.kl_loss_coef=0.01"
    "actor_rollout_ref.actor.kl_loss_type=low_var_kl"
    "actor_rollout_ref.actor.fsdp_config.param_offload=False"
    "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True"
    "actor_rollout_ref.actor.use_invalid_action_penalty=True"
    "actor_rollout_ref.actor.invalid_action_penalty_coef=0.1"
    "actor_rollout_ref.rollout.name=vllm"
    "actor_rollout_ref.rollout.n=1"
    "actor_rollout_ref.rollout.tensor_model_parallel_size=${TENSOR_PARALLEL_SIZE}"
    "actor_rollout_ref.rollout.gpu_memory_utilization=${GPU_MEMORY_UTILIZATION}"
    "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE}"
    "actor_rollout_ref.rollout.enable_chunked_prefill=False"
    "actor_rollout_ref.rollout.enforce_eager=False"
    "actor_rollout_ref.rollout.free_cache_engine=False"
    "actor_rollout_ref.rollout.val_kwargs.temperature=0.4"
    "actor_rollout_ref.rollout.val_kwargs.do_sample=True"
    "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE}"
    "actor_rollout_ref.ref.fsdp_config.param_offload=True"
    "env.env_name=webshop/WebAgentTextEnv"
    "env.seed=0"
    "env.max_steps=${MAX_STEPS}"
    "env.webshop.use_small=True"
    "env.webshop.human_goals=False"
    "${WEBSHOP_OBSERVATION_MODE_OVERRIDE}"
    "env.rollout.n=${GROUP_SIZE}"
    "env.resources_per_worker.num_cpus=${ENV_CPUS_PER_WORKER}"
    "trainer.critic_warmup=0"
    "trainer.logger=${TRAIN_LOGGERS}"
    "trainer.project_name=g-skill-webshop"
    "trainer.experiment_name=${EXPERIMENT_NAME}"
    "trainer.n_gpus_per_node=${N_GPUS}"
    "trainer.nnodes=1"
    "trainer.save_freq=${SAVE_FREQ}"
    "trainer.test_freq=${TEST_FREQ}"
    "trainer.total_epochs=${TOTAL_EPOCHS}"
    "trainer.total_training_steps=${TOTAL_TRAINING_STEPS}"
    "trainer.default_local_dir=${CHECKPOINT_DIR}"
    "trainer.resume_mode=${RESUME_MODE}"
    "trainer.val_before_train=${VAL_BEFORE_TRAIN}"
    "ray_init.num_cpus=${RAY_NUM_CPUS}"
)

if [[ "${ADV_ESTIMATOR}" == "graphgpo" ]]; then
    COMMON_OVERRIDES+=(
        "algorithm.gamma=0.20"
        "algorithm.graphgpo.step_advantage_w=1.0"
        "algorithm.graphgpo.episode_advantage_w=1.0"
        "algorithm.graphgpo.mode=mean_std_norm"
        "algorithm.graphgpo.normalize_distance=False"
    )
fi

echo "Starting ${METHOD} (${EXPERIMENT_NAME}); DEBUG_SMOKE=${DEBUG_SMOKE}"
exec "${PYTHON}" -m "${MODULE}" "${COMMON_OVERRIDES[@]}" "$@"
