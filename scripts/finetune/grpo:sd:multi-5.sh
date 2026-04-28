#!/bin/bash
#SBATCH --job-name=grpo:sd:multi-5
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=normal
#SBATCH --begin=now
#SBATCH --time=120:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --constraint=[80G|141G]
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

wandb_key="${WANDB_API_KEY}"

image_reward_http_proxy=None
image_reward_https_proxy=None
pick_score_http_proxy=None
pick_score_https_proxy=None
unified_reward_url=None

model_path="/path/to/stable-diffusion-3.5-medium"
hps_path="/path/to/hps/HPS_v2.1_compressed.pt"
hps_clip_path="/path/to/hps/open_clip_pytorch_model.bin"
open_clip_score_path="hf-hub:apple/DFN5B-CLIP-ViT-H-14-384"
image_reward_path="/path/to/image_reward/ImageReward.pt"
image_reward_med_config="/path/to/image_reward/med_config.json"
unified_reward_default_question_type="semantic"
unified_reward_num_workers=1
geneval_url="http://YOUR_GENEVAL_SERVER:PORT"

data_json_path="/path/to/preprocessed_embeddings/sd_ocr_rl_embeddings/prompt.json"

experiment_name="grpo:sd:multi-5"
reward_model="multi_reward_stage_3"
seed=714
sampler_seed=7144
sampling_steps=40
kl_coeff=0.3
multi_reward_mix="reward_aggr"
hps_weight=1.0
open_clip_score_weight=1.0
clip_score_weight=1.0
image_reward_weight=1.0
pick_score_weight=1.0
unified_reward_weight=1.0
geneval_weight=1.0
ocr_weight=1.0
gradient_accumulation_steps=48
dpm_algorithm_type="dpmsolver++"
dpm_solver_order=2
dpm_solver_type="midpoint"

torchrun --nproc_per_node=4 --master_port $free_port \
    fastvideo/train_grpo_sd.py \
    --seed $seed \
    --pretrained_model_name_or_path $model_path \
    --data_json_path $data_json_path \
    --gradient_checkpointing \
    --train_batch_size 24 \
    --dataloader_num_workers 4 \
    --gradient_accumulation_steps $gradient_accumulation_steps \
    --max_train_steps 300 \
    --learning_rate 3e-4 \
    --mixed_precision bf16 \
    --checkpointing_steps 15 \
    --cfg 1.0 \
    --output_dir ./outputs \
    --h 512 \
    --w 512 \
    --sampling_steps $sampling_steps \
    --lr_warmup_steps 0 \
    --sampler_seed $sampler_seed \
    --max_grad_norm 1.0 \
    --weight_decay 0.0001 \
    --num_generations 24 \
    --shift 3 \
    --clip_range 1e-0 \
    --adv_clip_max 5.0 \
    --experiment_name $experiment_name \
    --kl_coeff $kl_coeff \
    --reward_model $reward_model \
    --hps_path $hps_path \
    --hps_clip_path $hps_clip_path \
    --open_clip_score_path $open_clip_score_path \
    --image_reward_path $image_reward_path \
    --image_reward_med_config $image_reward_med_config \
    --image_reward_http_proxy $image_reward_http_proxy \
    --image_reward_https_proxy $image_reward_https_proxy \
    --pick_score_http_proxy $pick_score_http_proxy \
    --pick_score_https_proxy $pick_score_https_proxy \
    --unified_reward_url $unified_reward_url \
    --unified_reward_default_question_type $unified_reward_default_question_type \
    --unified_reward_num_workers $unified_reward_num_workers \
    --geneval_url $geneval_url \
    --multi_reward_mix $multi_reward_mix \
    --hps_weight $hps_weight \
    --open_clip_score_weight $open_clip_score_weight \
    --clip_score_weight $clip_score_weight \
    --image_reward_weight $image_reward_weight \
    --pick_score_weight $pick_score_weight \
    --unified_reward_weight $unified_reward_weight \
    --geneval_weight $geneval_weight \
    --ocr_weight $ocr_weight \
    --dpm_algorithm_type $dpm_algorithm_type \
    --dpm_solver_order $dpm_solver_order \
    --dpm_solver_type $dpm_solver_type \
    --wandb_key $wandb_key \
    --rollout_batch_size 144 \
    --optim_batch_size 6 \
    --decode_batch_size 48 \
    --grpo_samples 10 \
    --advantage_std "group" \
    --grpo_init_same "group" \
    --x0_pred \
    --self_normalize \
    --stratified_sampling \
    --optim_steps 1000 \
    --use_lora \
    --resume_from_checkpoint /path/to/multi-4/checkpoint/diffusion_pytorch_model.safetensors
