export HF_HOME="/scratch/$USER/.cache"
export TORCH_HOME="/scratch/$USER/.cache"
export N_GPUS=4
export BASE_MODEL="Qwen/Qwen2.5-32B-Instruct"
export DATA_DIR="/scratch/$USER/ToM-RL-main-2/ToM-RL-main/data/unified-hi-fan-exp"
export ROLLOUT_TP_SIZE=4
export EXPERIMENT_NAME="qwen32b-grpo-hi-fan-exp"
bash /scratch/$USER/ToM-RL-main-2/ToM-RL-main/scripts/32B_R++_4GPU_deep_dynamic.sh
