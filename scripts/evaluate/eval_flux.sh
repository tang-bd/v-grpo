#!/bin/bash
#SBATCH --job-name=eval:flux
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

torchrun --nproc_per_node=2 --master_port $free_port \
    fastvideo/eval/eval_flux.py \
    --output_json /path/to/output/mixed_rewards.jsonl \
    --prompt_file /path/to/output/vis_prompt.json \
    --batch_size 16 \
    --reward_model "all" \
    --hps_path "/path/to/hps/HPS_v2.1_compressed.pt" \
    --hps_clip_path "/path/to/hps/open_clip_pytorch_model.bin" \
    --open_clip_score_path "hf-hub:apple/DFN5B-CLIP-ViT-H-14-384" \
    --image_reward_path "/path/to/image_reward/ImageReward.pt" \
    --image_reward_med_config "/path/to/image_reward/med_config.json" \
    --unified_reward_url "http://YOUR_UNIFIED_REWARD_SERVER:PORT" \
    --unified_reward_default_question_type "semantic" \
    --unified_reward_num_workers 8