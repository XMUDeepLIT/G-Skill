#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat >&2 <<'EOF'
Usage: eval_webshop.sh --model-path <path_or_hf_id> --checkpoint <global_step_dir> [options] [-- <extra Hydra overrides>]

Evaluate a trained G-Skill (or GRPO / GraphGPO) checkpoint on the 64 WebShop
benchmark slots across sampling seeds (default: 0 1 2 3 4) with frozen skill
graphs, then aggregate mean +/- std metrics.

Options:
  --model-path <path>     Base model path or HuggingFace repo ID (required)
  --checkpoint <dir>      Trained checkpoint directory (e.g. outputs/.../ckpt/global_step_140)
  --graph-path <path>     Frozen skill_graphs directory or skill_graphs.tar.gz archive (required for g-skill-* methods)
  --method <name>         g-skill-grpo | g-skill-graphgpo | grpo | graphgpo (default: g-skill-grpo)
  --output-dir <dir>      Directory for per-seed outputs and summary.json (default: ./eval_results/webshop)
  --seeds "<s0 s1 ...>"   Space-separated sampling seeds (default: "0 1 2 3 4")
  --n-gpus <int>          Number of GPUs (default: 4)
  --tp-size <int>         vLLM tensor parallel size (default: 2)
EOF
}

MODEL_PATH=""
CHECKPOINT=""
GRAPH_PATH=""
METHOD="g-skill-grpo"
OUTPUT_DIR=""
SEEDS="0 1 2 3 4"
N_GPUS="${N_GPUS:-4}"
TP_SIZE="${TENSOR_PARALLEL_SIZE:-2}"
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --graph-path) GRAPH_PATH="$2"; shift 2 ;;
        --method) METHOD="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --seeds) SEEDS="$2"; shift 2 ;;
        --n-gpus) N_GPUS="$2"; shift 2 ;;
        --tp-size) TP_SIZE="$2"; shift 2 ;;
        --) shift; EXTRA_ARGS+=("$@"); break ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage; exit 2 ;;
    esac
done

[[ -n "${MODEL_PATH}" ]] || { echo "Error: --model-path is required" >&2; usage; exit 2; }

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/eval_results/webshop/${METHOD}}"
EVAL_DATA_DIR="${EVAL_DATA_DIR:-${REPO_ROOT}/data/verl-agent/text}"

case "${METHOD}" in
    g-skill-grpo)
        MODULE="recipe.g_skill.main_g_skill"
        ADV="grpo"
        IS_GSKILL=1
        OBS_MODE="env.webshop.observation_mode=text_rich"
        ;;
    g-skill-graphgpo)
        MODULE="recipe.g_skill.main_g_skill"
        ADV="graphgpo"
        IS_GSKILL=1
        OBS_MODE="env.webshop.observation_mode=text_rich"
        ;;
    grpo|graphgpo)
        MODULE="verl.trainer.main_ppo"
        ADV="grpo"
        IS_GSKILL=0
        OBS_MODE="+env.webshop.observation_mode=text_rich"
        ;;
    *)
        echo "Unknown method: ${METHOD}" >&2
        exit 2
        ;;
esac

if [[ "${IS_GSKILL}" == "1" ]]; then
    [[ -n "${GRAPH_PATH}" && ( -d "${GRAPH_PATH}" || -f "${GRAPH_PATH}" ) ]] || {
        echo "Error: --graph-path must point to a saved skill_graphs directory or .tar.gz archive for ${METHOD}" >&2
        exit 2
    }
fi

export PYTHONPATH="${REPO_ROOT}/agent_system/environments/env_package/webshop/webshop:${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
unset PYTORCH_CUDA_ALLOC_CONF  # vLLM CuMemAllocator rejects expandable_segments.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1

cd "${REPO_ROOT}"

if [[ ! -s "${EVAL_DATA_DIR}/train.parquet" || ! -s "${EVAL_DATA_DIR}/test.parquet" ]]; then
    "${PYTHON}" -m examples.data_preprocess.prepare \
        --mode text \
        --local_dir "$(dirname "${EVAL_DATA_DIR}")" \
        --train_data_size 16 \
        --val_data_size 64
fi

for SEED in ${SEEDS}; do
    SEED_DIR="${OUTPUT_DIR}/seed_${SEED}"
    mkdir -p "${SEED_DIR}"

    OVERRIDES=(
        "algorithm.adv_estimator=${ADV}"
        "algorithm.use_kl_in_reward=False"
        "data.train_files=${EVAL_DATA_DIR}/train.parquet"
        "data.val_files=${EVAL_DATA_DIR}/test.parquet"
        "data.train_batch_size=16"
        "data.val_batch_size=64"
        "data.max_prompt_length=16384"
        "data.max_response_length=512"
        "data.filter_overlong_prompts=True"
        "data.truncation=error"
        "data.return_raw_chat=True"
        "actor_rollout_ref.model.path=${MODEL_PATH}"
        "actor_rollout_ref.model.use_remove_padding=True"
        "actor_rollout_ref.model.enable_gradient_checkpointing=False"
        "actor_rollout_ref.actor.ppo_mini_batch_size=64"
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8"
        "actor_rollout_ref.actor.use_kl_loss=False"
        "actor_rollout_ref.actor.fsdp_config.param_offload=False"
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False"
        "actor_rollout_ref.rollout.name=vllm"
        "actor_rollout_ref.rollout.n=1"
        "actor_rollout_ref.rollout.tensor_model_parallel_size=${TP_SIZE}"
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.50"
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8"
        "actor_rollout_ref.rollout.enable_chunked_prefill=False"
        "actor_rollout_ref.rollout.enforce_eager=False"
        "actor_rollout_ref.rollout.free_cache_engine=False"
        "+actor_rollout_ref.rollout.seed=${SEED}"
        "actor_rollout_ref.rollout.val_kwargs.temperature=0.4"
        "actor_rollout_ref.rollout.val_kwargs.do_sample=True"
        "actor_rollout_ref.rollout.val_kwargs.n=1"
        "env.env_name=webshop/WebAgentTextEnv"
        "env.seed=0"
        "env.max_steps=15"
        "env.webshop.use_small=True"
        "env.webshop.human_goals=False"
        "${OBS_MODE}"
        "env.rollout.n=1"
        "env.resources_per_worker.num_cpus=0.1"
        "trainer.logger=[console]"
        "trainer.project_name=g-skill-eval"
        "trainer.experiment_name=webshop_${METHOD}_seed${SEED}"
        "trainer.n_gpus_per_node=${N_GPUS}"
        "trainer.nnodes=1"
        "trainer.save_freq=-1"
        "trainer.test_freq=-1"
        "trainer.total_epochs=1"
        "trainer.val_before_train=True"
        "trainer.val_only=True"
        "trainer.validation_data_dir=${SEED_DIR}"
    )

    if [[ -n "${CHECKPOINT}" ]]; then
        OVERRIDES+=(
            "trainer.resume_mode=resume_path"
            "trainer.resume_from_path=${CHECKPOINT}"
        )
    else
        OVERRIDES+=("trainer.resume_mode=disable")
    fi

    if [[ "${IS_GSKILL}" == "1" ]]; then
        OVERRIDES+=(
            "g_skill.save_trajectories=False"
            "g_skill.graph.load_path=${GRAPH_PATH}"
            "g_skill.graph.save_path=${SEED_DIR}/eval_graph_unused"
        )
    fi

    echo "=== Evaluating WebShop (${METHOD}, seed=${SEED}) ==="
    "${PYTHON}" -m "${MODULE}" "${OVERRIDES[@]}" "${EXTRA_ARGS[@]}"
done

"${PYTHON}" "${SCRIPT_DIR}/aggregate_eval.py" \
    --environment webshop \
    --inputs "${OUTPUT_DIR}"/seed_*/step_*.episodes.jsonl \
    --output "${OUTPUT_DIR}/summary.json"
