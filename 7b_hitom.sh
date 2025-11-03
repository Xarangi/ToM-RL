export HF_HOME='/scratch/ss14247/.cache'
export TORCH_HOME='/scratch/ss14247/.cache'
export N_GPUS=4
export BASE_MODEL='/scratch/ss14247/ToM-RL/checkpoints/unified-hi-fan-exp-sft/global_step_44'
export DATA_DIR='/scratch/ss14247/ToM-RL/data/unified-hi-fan-exp-reasoning'
export ROLLOUT_TP_SIZE=2
export EXPERIMENT_NAME=qwen-grpo-hi-fan-exp-reasoning
bash /scratch/ss14247/ToM-RL/scripts/7B_R++_4GPU_deep_dynamic_new.sh

