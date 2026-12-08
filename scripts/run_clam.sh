#!/bin/bash
# Train the baseline CLAM-SB on every tile and evaluate its degradation curve, all folds at once.
#
# The baseline follows the recipe in the cohort file's baseline block (ixtli-train-clam).
# Its evaluation gives the references ixtli is compared with: the classifier's attention
# (top k and weighted draw), random tiles, a jittered grid, the haematoxylin selector, and
# the level with every tile. With SELECTOR set to an ixtli run, the baseline is also
# evaluated with that run's selector choosing the tiles.
#
# Environment:
#   IXTLI_OUTPUT  output root (required)
#   GPUS          GPU indices, default "0"
#   FOLDS         folds, default "0 1 2 3 4 5 6 7 8 9"
#   RUN           run name, default clam
#   SEED          seed of the training order and initialisation, default 0
#   SELECTOR      ixtli run whose selector is paired with the baseline (optional)
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root:
#   scripts/run_clam.sh cohorts/tcga_brca_er/cohort.yaml
#   SELECTOR=ixtli_seed32 scripts/run_clam.sh cohorts/tcga_brca_er/cohort.yaml
set -uo pipefail
cd "$(dirname "$0")/.."
COHORT=${1:?usage: scripts/run_clam.sh COHORT}
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-clam}
SEED=${SEED:-0}
SELECTOR=${SELECTOR:-}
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
    if ! CUDA_VISIBLE_DEVICES=$g $PY -m ixtli_experiments.train.clam --cohort "$COHORT" --folds "$k" \
            --seed "$SEED" --run "$RUN" > "$LOGS/train_fold_$k.out" 2>&1 \
        || [ ! -f "$DIR/history_fold_$k.csv" ]; then
        say "!! fold $k: training failed, see $LOGS/train_fold_$k.out"; return 1
    fi
    say "fold $k trained"
    local eval_args=(--cohort "$COHORT" --classifier "$RUN" --folds "$k")
    if ! CUDA_VISIBLE_DEVICES=$g $PY -m ixtli_experiments.evaluate.degradation "${eval_args[@]}" \
            > "$LOGS/eval_fold_$k.out" 2>&1; then
        say "!! fold $k: evaluation failed, see $LOGS/eval_fold_$k.out"; return 1
    fi
    if [ -n "$SELECTOR" ] && ! CUDA_VISIBLE_DEVICES=$g $PY -m ixtli_experiments.evaluate.degradation \
            "${eval_args[@]}" --selector "$SELECTOR" --strategies selector_topk,selector_sample \
            > "$LOGS/eval_selector_fold_$k.out" 2>&1; then
        say "!! fold $k: evaluation with $SELECTOR failed, see $LOGS/eval_selector_fold_$k.out"
        return 1
    fi
    say "fold $k evaluated"
}

say "=== $RUN on $COHORT, seed $SEED, GPUs ${GPU_LIST[*]}"
i=0
for k in "${FOLD_LIST[@]}"; do
    fold "$k" "${GPU_LIST[$(( i % ${#GPU_LIST[@]} ))]}" &
    i=$(( i + 1 ))
done
wait
say "=== $RUN: $(ls "$DIR"/evaluation/fold_*_metrics.csv 2>/dev/null | wc -l) folds evaluated"
