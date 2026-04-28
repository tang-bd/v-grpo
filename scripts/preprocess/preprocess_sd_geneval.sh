#!/bin/bash
#SBATCH --job-name=preprocess:sd:geneval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=normal
#SBATCH --begin=now
#SBATCH --dependency=singleton
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=[80G|141G]
#SBATCH --mem=100GB
#SBATCH --cpus-per-task=32
#SBATCH --output=./%x-%j.out
#SBATCH --error=./%x-%j.err

export HF_HOME=/path/to/huggingface_cache

source /path/to/conda/etc/profile.d/mamba.sh
mamba activate your_env

PROJECT_DIR="/path/to/v-grpo"
cd "$PROJECT_DIR" || exit 1
export PYTHONPATH=${PYTHONPATH}:${PROJECT_DIR}

function find_free_port() {
    local start=24456
    local end=33456
    local free_port=24456
    for port in $(seq $start 100 $end)
    do
        (echo >/dev/tcp/localhost/$port) >/dev/null 2>&1
        if [[ $? -eq 1 ]]; then
            free_port=$port
            break
        fi
    done
    echo $free_port
}

free_port=$(find_free_port)

GPU_NUM=2
MODEL_PATH="/path/to/stable-diffusion-3.5-medium"
OUTPUT_DIR="/path/to/preprocessed_embeddings/sd_geneval_rl_embeddings"

torchrun --nproc_per_node=$GPU_NUM --master_port $free_port \
    fastvideo/data/preprocess_sd_geneval_embeddings.py \
    --model_path $MODEL_PATH \
    --output_dir $OUTPUT_DIR \
    --prompt_path "./data/geneval/train_metadata.jsonl"
