#!/usr/bin/env bash
set -euo pipefail

# --- user/cluster caches ---
export HF_HOME="/scratch/$USER/.cache"
export TORCH_HOME="/scratch/$USER/.cache"

# --- hardware layout ---
export N_GPUS=4
export ROLLOUT_TP_SIZE=4          # 32B across 4xGPU tensor-parallel

# --- pick dataset folder (relative to repo data dir) ---
# examples: unified-hi-fan-exp-reasoning  |  unified-hi-fan-exp  |  <your_other_dataset>
DATASET="${1:-unified-hi-fan-exp-reasoning}"
export DATA_DIR_ROOT="/scratch/$USER/ToM-RL-main-2/ToM-RL-main/data"
export DATA_DIR="$DATA_DIR_ROOT/$DATASET"

# --- base model (no SFT) ---
export BASE_MODEL="Qwen/Qwen2.5-32B-Instruct"

# --- experiment naming ---
export EXPERIMENT_NAME="qwen32b-grpo-${DATASET}"

# quick sanity
echo "[INFO] DATA_DIR = $DATA_DIR"
ls -lh "$DATA_DIR"/train.parquet "$DATA_DIR"/test.parquet

# hand off to the runner
bash /scratch/$USER/ToM-RL-main-2/ToM-RL-main/scripts/32B_R++_4GPU_deep_dynamic.sh
