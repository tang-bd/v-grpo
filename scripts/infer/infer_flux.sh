#!/bin/bash
#SBATCH --job-name=infer:flux
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=normal
#SBATCH --begin=now
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=[80G|141G]
#SBATCH --mem=200GB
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
total_sampling_steps=50
prompt_file="./data/hpdv2/prompts_test.txt"
batch_size=8

torchrun --nproc-per-node=1 --master_port $free_port \
    fastvideo/sample/sample_flux.py \
    --model_path "${ckpt_dir}/diffusion_pytorch_model.safetensors" \
    --prompts_file $prompt_file \
    --output_dir "${ckpt_dir}/vis_samples_40" \
    --output_json "${ckpt_dir}/vis_prompt_40.json" \
    --seed 666 \
    --mix_sampling_steps 40 \
    --total_sampling_steps $total_sampling_steps \
    --batch_size "${batch_size}" \
    --flux_baseline_model_dir "/path/to/FLUX.1-dev"
