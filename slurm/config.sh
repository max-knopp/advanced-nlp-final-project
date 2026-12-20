# Sourced by all jobs, which are submitted from the repository root.
MODEL_NAME="${MODEL_NAME:-qwen2.5-3b-instruct}"
BUDGET="${BUDGET:-1024}"

case "$MODEL_NAME" in
    qwen2.5-3b-instruct)
        HF_REPO="Qwen/Qwen2.5-3B-Instruct"
        HF_REVISION="aa8e72537993ba99e69dfaafa59ed015b17504d1" ;;
    llama-3.2-3b-instruct)
        HF_REPO="meta-llama/Llama-3.2-3B-Instruct"
        HF_REVISION="0cb88a4f764b7a12671c53f0838cd831a0843b95" ;;
    *) echo "unknown model: $MODEL_NAME" >&2; exit 1 ;;
esac

MODEL_PATH="models/$MODEL_NAME"
POOL_ROOT="data/generations/$MODEL_NAME"
RUNS_DIR="runs/$MODEL_NAME"
RESULTS_DIR="results/$MODEL_NAME"
PYTHON_MODULE="Python/3.12.3-GCCcore-13.3.0"

activate_env() {
    module load "$PYTHON_MODULE"
    source .venv/bin/activate
}
