#!/bin/bash
#SBATCH --job-name=eval:geneval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --qos=normal
#SBATCH --begin=now
#SBATCH --time=96:00:00
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --constraint=[24G|40G|48G|141G]
#SBATCH --mem=100GB
#SBATCH --cpus-per-task=16
#SBATCH --output=./%x-%j.out
#SBATCH --error=./%x-%j.err

source /path/to/conda/etc/profile.d/mamba.sh
mamba activate geneval

GENEVAL_DIR="/path/to/geneval"
GENEVAL_DET_MODEL="/path/to/geneval-det"
GENEVAL_IMAGES="/path/to/geneval_output_images"

cd "$GENEVAL_DIR" || exit 1
python evaluation/evaluate_images.py \
    "$GENEVAL_IMAGES" \
    --outfile "${GENEVAL_IMAGES}/results.jsonl" \
    --model-path "$GENEVAL_DET_MODEL"
