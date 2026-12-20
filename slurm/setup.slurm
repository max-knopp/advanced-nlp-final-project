#!/bin/bash
#SBATCH --job-name=setup
#SBATCH --output=logs/%x_%j.out
#SBATCH --partition=scavenge
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00

# Builds the environment, downloads both models and builds the MATH-4.5k test set.
set -euo pipefail
source slurm/config.sh
module load "$PYTHON_MODULE"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

for MODEL_NAME in qwen2.5-3b-instruct llama-3.2-3b-instruct; do
    source slurm/config.sh
    huggingface-cli download "$HF_REPO" --revision "$HF_REVISION" --local-dir "$MODEL_PATH" --exclude "original/*"
done
python src/build_math4500.py
