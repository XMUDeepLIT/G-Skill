#!/usr/bin/env bash
set -Eeuo pipefail

# Cold-start SFT for Qwen3-4B-Instruct-2507 on WebShop using our released
# HuggingFace SFT dataset (2,553 examples in LLaMA-Factory Alpaca format,
# already aligned with the WebShop prompt template and <thought> tags).
# All Qwen3-4B WebShop RL methods start from this shared SFT checkpoint.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON="${PYTHON:-python}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}"
SFT_DATASET_REPO="${SFT_DATASET_REPO:-Marquis03/G-Skill_WebShop_SFT_Data}"
DATA_DIR="${DATA_DIR:-${REPO_ROOT}/data/g_skill_webshop_sft}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_ROOT}/outputs/sft/qwen3_4b_webshop_sft}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/examples/sft/skillrl/qwen3_4b_webshop_full.yaml}"

export PYTHONPATH="${REPO_ROOT}/examples/sft/skillrl${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export FORCE_TORCHRUN="${FORCE_TORCHRUN:-1}"

mkdir -p "${DATA_DIR}" "$(dirname "${OUTPUT_DIR}")"
cd "${REPO_ROOT}"

# Download the released SFT dataset from HuggingFace if not already present locally.
if [[ ! -s "${DATA_DIR}/skillrl_webshop_sft.json" || ! -s "${DATA_DIR}/dataset_info.json" ]]; then
    "${PYTHON}" -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${SFT_DATASET_REPO}',
    repo_type='dataset',
    local_dir='${DATA_DIR}',
)
"
fi

llamafactory-cli train "${CONFIG_PATH}" \
    model_name_or_path="${BASE_MODEL_PATH}" \
    dataset_dir="${DATA_DIR}" \
    output_dir="${OUTPUT_DIR}" \
    "$@"
