#!/bin/bash
#SBATCH --job-name=sample
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=scavenge
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=0-3

# Samples 16 paths per training problem.
set -euo pipefail
source slurm/config.sh
activate_env
python src/sample_paths.py --model_name "$MODEL_NAME" --model_path "$MODEL_PATH" \
    --out_dir "$POOL_ROOT/1024" --shard "$SLURM_ARRAY_TASK_ID"
