#!/bin/bash
# Submits every run of the paper whose output does not exist yet. DRY=1 only prints the commands.
# Rerun it only once all submitted jobs have finished; it does not check the queue.
set -euo pipefail
mkdir -p logs

submit() {  # submit <job id to wait for, or ""> <sbatch arguments>
    local args=(--parsable --kill-on-invalid-dep=yes)
    [[ -n "$1" ]] && args+=(--dependency="afterok:$1")
    shift
    if [[ "${DRY:-0}" == 1 ]]; then
        echo "MODEL_NAME=$MODEL_NAME BUDGET=$BUDGET sbatch ${args[*]} $*" >&2
        echo "<job id>"
    else
        sbatch "${args[@]}" "$@"
    fi
}

has_samples() { compgen -G "$POOL_ROOT/$1/samples_3.jsonl*" > /dev/null; }

evaluate() {  # evaluate <trained run> <result name> <job id> <test sets>
    local set
    for set in $4; do
        [[ -f "$RESULTS_DIR/$2/$set/summary.json" ]] || submit "$3" slurm/evaluate.slurm "$1" "$set" "$2" > /dev/null
    done
}

missing() {  # missing <result name> <test sets>
    local set
    for set in $2; do [[ -f "$RESULTS_DIR/$1/$set/summary.json" ]] || return 0; done
    return 1
}

export MODEL_NAME BUDGET
for MODEL_NAME in qwen2.5-3b-instruct llama-3.2-3b-instruct; do
    SAMPLE_JOB=""
    SHORTEST_JOB=""
    for BUDGET in 1024 2048; do
        source slurm/config.sh
        POOL_JOB=""
        if [[ "$BUDGET" == 1024 ]]; then
            has_samples 1024 || SAMPLE_JOB=$(submit "" slurm/sample.slurm)
            POOL_JOB="$SAMPLE_JOB"
            RULES="shortest random adaptive min_length length_matched longest shortest4 hard_k all"
            evaluate baseline baseline "" "math500 math4500"
        else
            RULES="shortest random adaptive min_length length_matched longest"
            evaluate baseline baseline_e2048 "" math4500
        fi

        for RULE in $RULES; do
            RUN="$RULE"; [[ "$BUDGET" == 2048 ]] && RUN="${RULE}_2048"
            SETS="math4500"; [[ "$RUN" == shortest ]] && SETS="math500 math4500"
            missing "$RUN" "$SETS" || continue
            TRAIN_JOB=""
            if [[ ! -f "$RUNS_DIR/$RUN/config.json" ]]; then
                if [[ "$BUDGET" == 2048 && -z "$POOL_JOB" ]] && ! has_samples 2048; then
                    POOL_JOB=$(submit "$SAMPLE_JOB" slurm/extend.slurm)
                fi
                TIME="01:30:00"; [[ "$RULE" == shortest4 || "$RULE" == hard_k ]] && TIME="03:00:00"
                [[ "$RULE" == all ]] && TIME="08:00:00"
                TRAIN_JOB=$(submit "$POOL_JOB" --time="$TIME" slurm/train.slurm "$RULE" "$RUN")
            fi
            [[ "$RUN" == shortest ]] && SHORTEST_JOB="$TRAIN_JOB"
            evaluate "$RUN" "$RUN" "$TRAIN_JOB" "$SETS"
        done
    done

    # Evaluation noise (Appendix F): the 1,024-token models again with a 2,048-token limit.
    if [[ "$MODEL_NAME" == llama-3.2-3b-instruct ]]; then
        evaluate baseline baseline_e2048 "" math500
        evaluate shortest shortest_e2048 "$SHORTEST_JOB" math500
    fi
done
