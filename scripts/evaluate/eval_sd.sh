#!/bin/bash
#SBATCH --job-name=eval:sd
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=normal
#SBATCH --begin=now
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=[80G|141G]
#SBATCH --mem=100GB
#SBATCH --cpus-per-task=16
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

torchrun --nproc_per_node=2 --master_port $free_port fastvideo/eval/eval_sd.py \
    --model_type sd3 \
    --checkpoint_path "/path/to/checkpoint/diffusion_pytorch_model.safetensors" \
    --dataset_path "/path/to/dataset" \
    --dataset drawbench \
    --save_images \
    --output_dir "/path/to/evaluation_output" \
    --mixed_precision bf16 \
    --unified_reward_url "http://YOUR_UNIFIED_REWARD_SERVER:PORT"
