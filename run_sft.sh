set -x

if [ "$#" -lt 2 ]; then
    echo "Usage: run_gemma_7b.sh <nproc_per_node> <save_path> [other_configs...]"
    exit 1
fi

nproc_per_node=$1

# Shift the arguments so $@ refers to the rest
shift 2

torchrun --standalone --nnodes=1 --nproc_per_node=$nproc_per_node \
     -m verl.trainer.fsdp_sft_trainer \
    data.train_files=/scratch/ss14247/ToM-RL/data/unified-hi-reas_trace/train.parquet \
    data.val_files=/scratch/ss14247/ToM-RL/data/unified-hi-reas_trace/test.parquet \
    data.prompt_key=extra_info \
    data.response_key=extra_info \
    data.prompt_dict_keys=['prompt'] \
    data.response_dict_keys=['thinking_response'] \
    data.micro_batch_size_per_gpu=1 \
    data.train_batch_size=8 \
    data.max_length=5000 \
    model.partial_pretrain=/scratch/ss14247/.cache/Qwen-Qwen2.5-7B-Instruct \
    trainer.default_local_dir=/scratch/ss14247/ToM-RL/checkpoints \
    trainer.project_name=tom-sft \
    trainer.experiment_name=ToM-Reasoning \
    trainer.total_epochs=10 \
    trainer.logger='["console","wandb"]' $@