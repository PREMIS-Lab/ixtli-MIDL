#!/bin/bash
# Train and evaluate ZoomMIL (5x -> 10x -> 20x, ixtli_experiments.competitors.zoommil) on one cohort as one
# Slurm job: every fold on one GPU, two at a time.
#
# Each fold is trained with ZoomMIL's recipe at K tiles zoomed per level (the budget at 20x is
# 4K: 64 tiles for K = 16) and evaluated on the test partition, writing the strategy zoommil at
# that budget. Folds already trained or evaluated are skipped, so the job can be submitted
# again. Logs of each fold go to <run>/logs/.
#
# The cohort file needs the competitors block with the 10x and 5x features
# (the `competitors` block of cohorts/<cohort>/cohort.yaml). As in run_ixtli.sh, the folds share the job so that
# the feature bags are read from the file server once and then served from the page cache, which
# Slurm counts against the job's memory: the 5x, 10x and 20x bags take 30 GB on TCGA-BRCA and
# 13 GB on CAMELYON17. Measured on an A100 with fold 0 (k = 16): an epoch takes 125 s with cold
# reads and 71 s with cached bags on TCGA-BRCA, 30-40 s on CAMELYON17; a fold needs 1.9 GB of RAM
# and 0.4 GB of GPU memory (plus the CUDA context); the test evaluation of a fold takes under a
# minute. 48G holds two folds and the TCGA-BRCA bags; 24G is enough for CAMELYON17.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   COHORT        cohort file with a competitors block (required)
#   IXTLI_OUTPUT  output root (required)
#   K             tiles zoomed per level, default 16
#   RUN           run name, default zoommil_k$K
#   SEED          seed, default 32; fold k uses SEED + k
#   FOLDS         folds, default "0 1 2 3 4 5 6 7 8 9"
#   PARALLEL      folds at once, default 2
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   COHORT=cohorts/tcga_brca_er/cohort.yaml sbatch -J zoommil16_brca scripts/slurm/run_zoommil.sh
#   K=4 COHORT=cohorts/tcga_brca_er/cohort.yaml sbatch -J zoommil4_brca scripts/slurm/run_zoommil.sh
#SBATCH --job-name=zoommil
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
set -uo pipefail

: "${COHORT:?set COHORT to a cohort file with a competitors block}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
K=${K:-16}
RUN=${RUN:-zoommil_k$K}
SEED=${SEED:-32}
read -r -a FOLD_LIST <<< "${FOLDS:-0 1 2 3 4 5 6 7 8 9}"
PARALLEL=${PARALLEL:-2}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "run $RUN  k $K  cohort $COHORT  folds ${FOLD_LIST[*]}, $PARALLEL at a time"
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
    if ! "$PY" -m ixtli_experiments.competitors.zoommil train --cohort "$COHORT" --folds "$k" --seed "$SEED" \
            --run "$RUN" --k "$K" --workers 0 > "$LOGS/train_fold_$k.out" 2>&1 \
        || [ ! -f "$DIR/history_fold_$k.csv" ]; then
        echo "!! fold $k: training failed, see $LOGS/train_fold_$k.out"; return 1
    fi
    echo "fold $k trained $(date '+%H:%M')"
    if ! "$PY" -m ixtli_experiments.competitors.zoommil evaluate --cohort "$COHORT" --run "$RUN" --folds "$k" \
            > "$LOGS/eval_fold_$k.out" 2>&1; then
        echo "!! fold $k: evaluation failed, see $LOGS/eval_fold_$k.out"; return 1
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
