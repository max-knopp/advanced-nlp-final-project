#!/bin/bash
#SBATCH --job-name=extend
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=scavenge
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --array=0-3

# Extends the 1,024-token samples to the 2,048-token pool.
set -euo pipefail
source slurm/config.sh
activate_env
python src/extend_samples.py --model_name "$MODEL_NAME" --model_path "$MODEL_PATH" \
    --in_file "$(ls "$POOL_ROOT"/1024/samples_"$SLURM_ARRAY_TASK_ID".jsonl*)" \
    --out_file "$POOL_ROOT/2048/samples_$SLURM_ARRAY_TASK_ID.jsonl" --seed "$((100 + SLURM_ARRAY_TASK_ID))"
