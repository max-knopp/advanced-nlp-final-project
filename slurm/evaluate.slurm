#!/bin/bash
#SBATCH --job-name=evaluate
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=scavenge
#SBATCH --gres=gpu:a30:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00

# Usage: sbatch slurm/evaluate.slurm <trained run, or "baseline"> <math500|math4500> <result name>
set -euo pipefail
source slurm/config.sh
activate_env
if [[ "$1" == baseline ]]; then
    ARGS=(--model_path "$MODEL_PATH" --baseline)
else
    ARGS=(--model_path "$RUNS_DIR/$1")
fi
python src/evaluate.py "${ARGS[@]}" --model_name "$MODEL_NAME" --test_set "$2" --budget "$BUDGET" \
    --out_dir "$RESULTS_DIR/$3/$2"
