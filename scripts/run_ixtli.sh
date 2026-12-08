#!/bin/bash
# Train and evaluate ixtli on one cohort, all folds at once.
#
# Each fold is trained with ixtli-train and then evaluated with ixtli-evaluate (every
# strategy, test partition). Folds are assigned to the GPUs in GPUS in turn. Logs go to
# <run>/logs/. A fold with checkpoints is not retrained and a strategy with predictions is
# not re-evaluated, so running the script again resumes a run; the trainer refuses a run
# name that holds other settings.
#
# Arguments after SEED are passed to the trainer, for ablations; give such a run its own RUN.
#
# Environment:
#   IXTLI_OUTPUT  output root (required)
#   GPUS          GPU indices, default "0"
#   FOLDS         folds, default "0 1 2 3 4 5 6 7 8 9"
#   RUN           run name, default ixtli_seed<SEED>
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root:
#   scripts/run_ixtli.sh cohorts/tcga_brca_er/cohort.yaml 32
#   RUN=ixtli_align0_seed32 scripts/run_ixtli.sh cohorts/tcga_brca_er/cohort.yaml 32 --attn-align 0
set -uo pipefail
cd "$(dirname "$0")/.."
USAGE='usage: scripts/run_ixtli.sh COHORT SEED [TRAINER ARGS...]'
COHORT=${1:?$USAGE}
SEED=${2:?$USAGE}
shift 2
EXTRA=("$@")
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-ixtli_seed${SEED}}
read -r -a GPU_LIST <<< "${GPUS:-0}"
read -r -a FOLD_LIST <<< "${FOLDS:-0 1 2 3 4 5 6 7 8 9}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

DIR=$($PY -c 'import sys; from ixtli import config
print(config.run_dir(config.output_root(), config.load_cohort(sys.argv[1]), sys.argv[2]))' \
      "$COHORT" "$RUN") || exit 1
LOGS=$DIR/logs
mkdir -p "$LOGS"
say(){ echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOGS/run.out"; }

fold(){  # FOLD GPU
    local k=$1 g=$2
    if ! CUDA_VISIBLE_DEVICES=$g $PY -m ixtli.train.ixtli --cohort "$COHORT" --folds "$k" \
            --seed "$SEED" --run "$RUN" "${EXTRA[@]}" > "$LOGS/train_fold_$k.out" 2>&1 \
        || [ ! -f "$DIR/checkpoints/head_fold_$k.pt" ]; then
        say "!! fold $k: training failed, see $LOGS/train_fold_$k.out"; return 1
    fi
    say "fold $k trained"
    if ! CUDA_VISIBLE_DEVICES=$g $PY -m ixtli_experiments.evaluate.degradation --cohort "$COHORT" \
            --classifier "$RUN" --folds "$k" > "$LOGS/eval_fold_$k.out" 2>&1 \
        || [ ! -f "$DIR/evaluation/fold_${k}_metrics.csv" ]; then
        say "!! fold $k: evaluation failed, see $LOGS/eval_fold_$k.out"; return 1
    fi
    say "fold $k evaluated"
}

say "=== $RUN on $COHORT, seed $SEED, trainer args: ${EXTRA[*]:-none}, GPUs ${GPU_LIST[*]}"
i=0
for k in "${FOLD_LIST[@]}"; do
    fold "$k" "${GPU_LIST[$(( i % ${#GPU_LIST[@]} ))]}" &
    i=$(( i + 1 ))
done
wait
say "=== $RUN: $(ls "$DIR"/evaluation/fold_*_metrics.csv 2>/dev/null | wc -l) folds evaluated"
