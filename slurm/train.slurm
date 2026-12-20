#!/bin/bash
#SBATCH --job-name=train
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=acltr
#SBATCH --gres=gpu:a100_80gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=01:30:00

# Usage: sbatch slurm/train.slurm <rule> <run name>
set -euo pipefail
source slurm/config.sh
activate_env
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python src/train.py --model_path "$MODEL_PATH" --pool_dir "$POOL_ROOT/$BUDGET" --budget "$BUDGET" \
    --rule "$1" --out_dir "$RUNS_DIR/$2"
