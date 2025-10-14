export HF_HOME='/scratch/ss14247/.cache'
export TORCH_HOME='/scratch/ss14247/.cache'
export N_GPUS=4
export BASE_MODEL='/scratch/ss14247/.cache/Qwen2.5-1.5B-Instruct'
export DATA_DIR='/scratch/ss14247/ToM-RL/data/unified-hi-fan-exp'
export ROLLOUT_TP_SIZE=1
export EXPERIMENT_NAME=unified-hi-fan-exp-1.5B
bash /scratch/ss14247/ToM-RL/scripts/7B_R++_4GPU_deep_dynamic_new.sh

