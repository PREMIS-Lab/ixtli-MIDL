#!/bin/bash
# Train and evaluate a full-bag baseline (CLAM-SB) on one cohort as one Slurm job: every fold on
# one GPU, two at a time.
#
# Each fold is trained with ixtli-train-clam, following the baseline block of the cohort file,
# and evaluated on the test partition with every strategy: the classifier's attention (top k
# and weighted draw, the post-hoc oracle), random tiles, a jittered grid, the haematoxylin
# selector and every tile. With SELECTOR set to an ixtli run, each fold is also evaluated with
# that run's selector choosing the tiles; submit with --dependency=afterok:<ixtli job>. ABMIL
# with gated attention is this baseline with bag_weight 1.0 in a copy of the cohort file. Folds
# already trained or evaluated are skipped, so the job can be submitted again. Logs of each fold
# go to <run>/logs/.
#
# As in run_ixtli.sh, the folds share the job so that the feature bags are read from the file
# server once and then served from the page cache. Measured on TCGA-BRCA ER: an epoch takes
# about 14 minutes with cold reads; a fold needs 1.8 GB of RAM and 2.8 GB of GPU memory; CLAM's
# recipe trains at least 50 epochs.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   COHORT        cohort file (required)
#   IXTLI_OUTPUT  output root (required)
#   RUN           run name, default clam
#   SEED          seed of the training order and initialisation, default 32; fold k uses SEED + k
#   SELECTOR      ixtli run whose selector is paired with the baseline (optional)
#   FOLDS         folds, default "0 1 2 3 4 5 6 7 8 9"
#   PARALLEL      folds at once, default 2
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   COHORT=cohorts/tcga_brca_er/cohort.yaml SELECTOR=ixtli_seed32 \
#       sbatch -J clam_brca --dependency=afterok:<ixtli job> scripts/slurm/run_clam.sh
#   RUN=abmil COHORT=cohorts/local/tcga_brca_er_abmil.yaml sbatch -J abmil_brca scripts/slurm/run_clam.sh
#SBATCH --job-name=clam
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
set -uo pipefail

: "${COHORT:?set COHORT to a cohort file}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-clam}
SEED=${SEED:-32}
SELECTOR=${SELECTOR:-}
read -r -a FOLD_LIST <<< "${FOLDS:-0 1 2 3 4 5 6 7 8 9}"
PARALLEL=${PARALLEL:-2}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "run $RUN  cohort $COHORT  folds ${FOLD_LIST[*]}, $PARALLEL at a time  selector ${SELECTOR:-none}"
echo "node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || exit 3
DIR=$("$PY" -c 'import sys; from ixtli import config
print(config.run_dir(config.output_root(), config.load_cohort(sys.argv[1]), sys.argv[2]))' "$COHORT" "$RUN") \
    || exit 3
LOGS=$DIR/logs
mkdir -p "$LOGS"

fold(){  # FOLD
    local k=$1
    # The data loader reads in the main process: one CPU per fold.
    if ! "$PY" -m ixtli_experiments.train.clam --cohort "$COHORT" --folds "$k" --seed "$SEED" --run "$RUN" \
            --workers 0 > "$LOGS/train_fold_$k.out" 2>&1 \
        || [ ! -f "$DIR/history_fold_$k.csv" ]; then
        echo "!! fold $k: training failed, see $LOGS/train_fold_$k.out"; return 1
    fi
    echo "fold $k trained $(date '+%H:%M')"
    if ! "$PY" -m ixtli_experiments.evaluate.degradation --cohort "$COHORT" --classifier "$RUN" --folds "$k" \
            > "$LOGS/eval_fold_$k.out" 2>&1; then
        echo "!! fold $k: evaluation failed, see $LOGS/eval_fold_$k.out"; return 1
    fi
    if [ -n "$SELECTOR" ] && ! "$PY" -m ixtli_experiments.evaluate.degradation --cohort "$COHORT" \
            --classifier "$RUN" --folds "$k" --selector "$SELECTOR" \
            --strategies selector_topk,selector_sample > "$LOGS/eval_selector_fold_$k.out" 2>&1; then
        echo "!! fold $k: evaluation with $SELECTOR failed, see $LOGS/eval_selector_fold_$k.out"; return 1
    fi
    echo "fold $k evaluated $(date '+%H:%M')"
}

FAILED=$LOGS/failed_folds_${SLURM_JOB_ID:-local}
for k in "${FOLD_LIST[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 20; done
    { fold "$k" || echo "$k" >> "$FAILED"; } &
done
wait
failed=$(cat "$FAILED" 2>/dev/null | tr '\n' ' ')
echo "=== $RUN: $(ls "$DIR"/evaluation/fold_*_metrics.csv 2>/dev/null | wc -l) folds evaluated; failed: ${failed:-none}  $(date)"
[ -z "$failed" ]
