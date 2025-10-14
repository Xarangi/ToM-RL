export HF_HOME='/scratch/ss14247/.cache'
export TORCH_HOME='/scratch/ss14247/.cache'
export N_GPUS=4
export BASE_MODEL='/scratch/ss14247/.cache/Qwen-Qwen2.5-7B-Instruct'
export ROLLOUT_TP_SIZE=2

for set in 2 3 4; do
    echo "Starting training for set_${set}"

    export DATA_DIR="/scratch/ss14247/ToM-RL/data/unified-hi-single-${set}"
    export EXPERIMENT_NAME="curriculum-hitom-set_${set}"

    # Run training script
    bash /scratch/ss14247/ToM-RL/scripts/7B_R++_4GPU_deep_dynamic_new.sh

done

echo "Curriculum learning finished!"