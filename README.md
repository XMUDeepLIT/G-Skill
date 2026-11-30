<div align="center">

# G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning

<p>
  <a href="https://arxiv.org/abs/2611.36935"><img src="https://img.shields.io/badge/arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/collections/Marquis03/g-skill"><img src="https://img.shields.io/badge/HuggingFace-F59E0B?style=for-the-badge&logo=huggingface&logoColor=white" alt="HuggingFace"></a>
  <a href="https://xmudeeplit.github.io/G-Skill/"><img src="https://img.shields.io/badge/Project_Page-6801CA?style=for-the-badge&logo=googlechrome&logoColor=white" alt="Project Page"></a>
</p>

<p>
  <em>Persistent task-specific state-transition graphs that construct and evolve dual-granularity skills in place with <strong>zero LLM calls</strong>.</em>
</p>

<img src="figs/framework.png" width="95%" alt="G-Skill Framework Overview">

</div>

## 🔥 News

- **[2026.11]** 📄 Our paper is now available on [arXiv (2611.36935)](https://arxiv.org/abs/2611.36935)!
- **[2026.11]** 🚀 Code, interactive [Project Page](https://xmudeeplit.github.io/G-Skill/), 9 trained checkpoints (with frozen step-140 skill graphs), and the WebShop SFT dataset are released on [HuggingFace](https://huggingface.co/collections/Marquis03/g-skill).

## 💡 Overview

Existing skill-learning methods for agentic RL distill isolated trajectories into standalone text summaries using costly LLM calls and evolve the skill bank only by adding or evicting whole entries. **G-Skill** replaces isolated text distillation with persistent task-specific state-transition graphs:

- **🔗 Graph-Grounded Representation**: Merges rollout trajectories across sampling rounds into one persistent state-transition graph per task instance, preserving shared states and cross-trajectory shortcuts.
- **⚡ Zero-LLM Algorithmic Construction**: Runs linear-time reverse BFS (`O(|S| + |E|)`, 0.030–0.071 ms/graph on CPU) to derive shortest-path **Task Skills** and helpfulness-ranked **Step Skills** without extra LLM calls.
- **🔄 Fine-Grained In-Place Evolution**: As new rollouts expand each graph, Task Skill procedures shorten and Step Skill action rankings update in place, retrieved via BM25 to guide both **GRPO** and **GraphGPO**.

## 📊 Main Results

Standardized 5-seed evaluation (`temperature=0.4`, `env.seed=0`, sampling seeds `0–4`) on **ALFWorld** (`valid_seen`, 140 games) and **WebShop** (64 slots) at step 140:

| Backbone | Method | ALFWorld All (%) | WebShop Score | WebShop Success (%) |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen2.5-3B-Instruct** | GRPO | 76.9 ± 3.0 | 74.9 ± 3.3 | 62.8 ± 3.4 |
| | **+ G-Skill (GRPO)** | **83.4 ± 1.2** | **92.6 ± 2.0** | **89.4 ± 2.0** |
| | GraphGPO | 86.1 ± 2.1 | 83.3 ± 1.9 | 73.8 ± 2.5 |
| | **+ G-Skill (GraphGPO)** | **87.9 ± 0.9** | **97.0 ± 1.1** | **92.8 ± 1.4** |
| **Qwen3-4B-Instruct-2507** | GRPO | 38.7 ± 2.3 | 60.5 ± 15.9 | 48.4 ± 10.5 |
| | **+ G-Skill (GRPO)** | **77.6 ± 2.3** | **86.7 ± 1.5** | **74.7 ± 2.8** |
| | GraphGPO | 88.3 ± 0.8 | 65.0 ± 2.4 | 55.3 ± 1.4 |
| | **+ G-Skill (GraphGPO)** | **91.9 ± 1.1** | **91.6 ± 1.6** | **83.4 ± 0.9** |

> [!NOTE]
> On WebShop with **Qwen3-4B-Instruct-2507**, all methods initialize from the shared cold-start SFT checkpoint ([`Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_SFT`](https://huggingface.co/Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_SFT)). Interactive per-subtask charts, PCA distributions, and ablations are available on the [Project Page](https://xmudeeplit.github.io/G-Skill/).

## 🤗 Released Models & Dataset

All checkpoints (each bundled with its frozen step-140 `skill_graphs.tar.gz`) and the WebShop cold-start SFT dataset are hosted in the **[G-Skill HuggingFace Collection](https://huggingface.co/collections/Marquis03/g-skill)**:

| Artifact | Backbone / Format | Benchmark | Backend | HuggingFace Repo |
| :--- | :--- | :---: | :---: | :--- |
| **G-Skill (GRPO)** | Qwen2.5-3B-Instruct | ALFWorld | GRPO | [`Marquis03/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GRPO`](https://huggingface.co/Marquis03/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GRPO) |
| **G-Skill (GraphGPO)** | Qwen2.5-3B-Instruct | ALFWorld | GraphGPO | [`Marquis03/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GraphGPO`](https://huggingface.co/Marquis03/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GraphGPO) |
| **G-Skill (GRPO)** | Qwen2.5-3B-Instruct | WebShop | GRPO | [`Marquis03/G-Skill_Qwen2.5-3B-Instruct_WebShop_GRPO`](https://huggingface.co/Marquis03/G-Skill_Qwen2.5-3B-Instruct_WebShop_GRPO) |
| **G-Skill (GraphGPO)** | Qwen2.5-3B-Instruct | WebShop | GraphGPO | [`Marquis03/G-Skill_Qwen2.5-3B-Instruct_WebShop_GraphGPO`](https://huggingface.co/Marquis03/G-Skill_Qwen2.5-3B-Instruct_WebShop_GraphGPO) |
| **G-Skill (GRPO)** | Qwen3-4B-Instruct-2507 | ALFWorld | GRPO | [`Marquis03/G-Skill_Qwen3-4B-Instruct-2507_ALFWorld_GRPO`](https://huggingface.co/Marquis03/G-Skill_Qwen3-4B-Instruct-2507_ALFWorld_GRPO) |
| **G-Skill (GraphGPO)** | Qwen3-4B-Instruct-2507 | ALFWorld | GraphGPO | [`Marquis03/G-Skill_Qwen3-4B-Instruct-2507_ALFWorld_GraphGPO`](https://huggingface.co/Marquis03/G-Skill_Qwen3-4B-Instruct-2507_ALFWorld_GraphGPO) |
| **WebShop SFT Data** | 2,553 examples (Alpaca JSON) | WebShop | SFT | [`Marquis03/G-Skill_WebShop_SFT_Data`](https://huggingface.co/datasets/Marquis03/G-Skill_WebShop_SFT_Data) |
| **WebShop SFT Ckpt** | Qwen3-4B-Instruct-2507 | WebShop | SFT | [`Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_SFT`](https://huggingface.co/Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_SFT) |
| **G-Skill (GRPO)** | Qwen3-4B-WebShop-SFT | WebShop | GRPO | [`Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_GRPO`](https://huggingface.co/Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_GRPO) |
| **G-Skill (GraphGPO)** | Qwen3-4B-WebShop-SFT | WebShop | GraphGPO | [`Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_GraphGPO`](https://huggingface.co/Marquis03/G-Skill_Qwen3-4B-Instruct-2507_WebShop_GraphGPO) |

## 🚀 Quick Start

### 1. Installation

We recommend separate conda environments for **ALFWorld** and **WebShop** (tested with Python 3.10, PyTorch 2.8.0, vLLM 0.11.0, Transformers 4.57.3, Ray 2.50.0, FlashAttention 2).

<details open>
<summary><strong>ALFWorld Environment</strong></summary>

```bash
conda create -n gskill-alfworld python=3.10 -y && conda activate gskill-alfworld
pip install torch==2.8.0 vllm==0.11.0
pip install flash-attn --no-build-isolation --no-cache-dir
pip install -e .
pip install alfworld==0.4.2 gymnasium==0.29.1 stable-baselines3==2.6.0

export ALFWORLD_DATA="${HOME}/.cache/alfworld"
alfworld-download -f
```

</details>

<details>
<summary><strong>WebShop Environment</strong></summary>

```bash
conda create -n gskill-webshop python=3.10 -y && conda activate gskill-webshop
pip install torch==2.8.0 vllm==0.11.0
pip install flash-attn --no-build-isolation --no-cache-dir
pip install -e .

cd agent_system/environments/env_package/webshop/webshop
bash setup.sh -d small
cd ../../../../..
```

</details>

You can quickly verify the installation via `pytest recipe/g_skill/tests -q` (CPU) or a 1-step GPU smoke check with `DEBUG_SMOKE=1 bash recipe/g_skill/scripts/run_qwen2_5_3b_alfworld_grpo.sh`.

### 2. Training

Launch scripts in [`recipe/g_skill/scripts/`](recipe/g_skill/scripts/) default to **140 steps on 4 GPUs** (`N_GPUS=4`, `TENSOR_PARALLEL_SIZE=2`) and save checkpoints and persistent skill graphs under `outputs/<experiment_name>/`:

```bash
# ALFWorld (activate gskill-alfworld)
bash recipe/g_skill/scripts/run_qwen2_5_3b_alfworld_grpo.sh
bash recipe/g_skill/scripts/run_qwen2_5_3b_alfworld_graphgpo.sh
bash recipe/g_skill/scripts/run_qwen3_4b_alfworld_grpo.sh
bash recipe/g_skill/scripts/run_qwen3_4b_alfworld_graphgpo.sh

# WebShop (activate gskill-webshop)
bash recipe/g_skill/scripts/run_qwen2_5_3b_webshop_grpo.sh
bash recipe/g_skill/scripts/run_qwen2_5_3b_webshop_graphgpo.sh
bash recipe/g_skill/scripts/run_qwen3_4b_webshop_grpo.sh
bash recipe/g_skill/scripts/run_qwen3_4b_webshop_graphgpo.sh
```

<details>
<summary><strong>Optional: Cold-Start SFT, Skill-Free Baselines & WebShop Ablations</strong></summary>

```bash
# Retrain Qwen3-4B WebShop cold-start SFT via LLaMA-Factory
bash recipe/g_skill/scripts/run_sft_qwen3_4b_webshop.sh

# Skill-free GRPO / GraphGPO baselines
MODEL_PATH=Qwen/Qwen2.5-3B-Instruct MODEL_NAME_TAG=qwen2_5_3b \
  bash recipe/g_skill/scripts/run_alfworld_common.sh grpo
MODEL_PATH=Qwen/Qwen2.5-3B-Instruct MODEL_NAME_TAG=qwen2_5_3b \
  bash recipe/g_skill/scripts/run_alfworld_common.sh graphgpo

# Table 2 WebShop ablations (Qwen2.5-3B + GRPO)
bash recipe/g_skill/scripts/run_webshop_ablations.sh single_trajectory
bash recipe/g_skill/scripts/run_webshop_ablations.sh wo_task_skill
bash recipe/g_skill/scripts/run_webshop_ablations.sh wo_step_skill
bash recipe/g_skill/scripts/run_webshop_ablations.sh wo_graph_evolution
bash recipe/g_skill/scripts/run_webshop_ablations.sh random_retrieval
```

</details>

### 3. Evaluation

Evaluate a released HuggingFace checkpoint directly (its bundled `skill_graphs.tar.gz` loads automatically without extraction):

```bash
hf download Marquis03/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GRPO \
  --local-dir ./checkpoints/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GRPO

bash recipe/g_skill/scripts/eval_alfworld.sh \
  --model-path ./checkpoints/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GRPO \
  --graph-path ./checkpoints/G-Skill_Qwen2.5-3B-Instruct_ALFWorld_GRPO/skill_graphs.tar.gz \
  --method g-skill-grpo \
  --output-dir eval_results/qwen2_5_3b/alfworld/g_skill_grpo
```

<details>
<summary><strong>Evaluating Local FSDP Checkpoints & Rebuilding Step-140 Skill Graphs</strong></summary>

```bash
# ALFWorld / WebShop (pass --checkpoint for unmerged FSDP checkpoints)
bash recipe/g_skill/scripts/eval_alfworld.sh \
  --model-path Qwen/Qwen2.5-3B-Instruct \
  --checkpoint outputs/g_skill_grpo_qwen2_5_3b_alfworld/ckpt/global_step_140 \
  --graph-path outputs/g_skill_grpo_qwen2_5_3b_alfworld/skill_graphs \
  --method g-skill-grpo \
  --output-dir eval_results/qwen2_5_3b/alfworld/g_skill_grpo

# Reconstruct exact step-140 skill graph snapshot from trajectories
python recipe/g_skill/scripts/rebuild_skill_graph.py \
  --trajectory-root outputs/<experiment_name>/trajectories \
  --output outputs/<experiment_name>/skill_graphs_step140 \
  --train-rollouts 140 \
  --environment alfworld
```

</details>

For detailed configuration options, see [`recipe/g_skill/README.md`](recipe/g_skill/README.md).

## 🙏 Acknowledgements

Built upon [veRL](https://github.com/volcengine/verl), [verl-agent](https://github.com/langfengQ/verl-agent), and [GraphGPO](https://github.com/langfengQ/verl-agent/tree/master/recipe/GraphGPO). We also thank [ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/WebShop), and [SkillRL](https://github.com/aiming-lab/SkillRL) for open-sourcing their environments and datasets.

## 📝 Citation

If you find **G-Skill** helpful in your research, please consider citing:

```bibtex
@misc{hou2026gskillgraphgroundedskillevolution,
      title={G-Skill: Graph-Grounded Skill Evolution for Agentic Reinforcement Learning},
      author={Jue Hou and Chengyi Yang and Renxu Bao and Zhishang Xiang and Junnan Zhu and Delai Qiu and Yining Wang and Shengping Liu and Jinsong Su},
      year={2026},
      eprint={2611.36935},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.36935},
}
```
