#!/bin/bash
#SBATCH --job-name=infer:sd
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=normal
#SBATCH --begin=now
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --constraint=[48G|80G|141G]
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

ckpt_dir="/path/to/checkpoint_dir"
ckpt_path="${ckpt_dir}/diffusion_pytorch_model.safetensors"
prompt_file="./data/drawbench/test.txt"
base_model_path="/path/to/stable-diffusion-3.5-medium"
num_inference_steps=40
guidance_scale=1.0
resolution=512
seed=666
torchrun --nproc-per-node=2 --master_port $free_port \
    fastvideo/sample/sample_sd.py \
    --base_model_path "${base_model_path}" \
    --checkpoint_path "${ckpt_path}" \
    --prompts_file "${prompt_file}" \
    --output_dir "data/vis_samples_sd3" \
    --output_json "data/vis_prompt_sd3.json" \
    --seed "${seed}" \
    --num_inference_steps "${num_inference_steps}" \
    --guidance_scale "${guidance_scale}" \
    --resolution "${resolution}" \
    --mixed_precision bf16 \
    --batch_size 2
