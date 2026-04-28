#!/bin/bash
#SBATCH --job-name=infer:sd:geneval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=normal
#SBATCH --begin=now
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --constraint=[48G|80G]
#SBATCH --mem=200GB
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

accelerate launch --main_process_port $free_port \
    fastvideo/sample/sample_sd_geneval.py \
    --metadata_file "/path/to/geneval/prompts/evaluation_metadata.jsonl" \
    --base_model_path "/path/to/stable-diffusion-3.5-medium" \
    --checkpoint_path "/path/to/checkpoint/diffusion_pytorch_model.safetensors" \
    --output_dir "/path/to/output/geneval" \
    --batch_size 4 \
    --seed 42 \
    --use_lora
