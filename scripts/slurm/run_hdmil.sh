#!/bin/bash
# Train and evaluate HDMIL (ixtli_experiments.competitors.hdmil) on one cohort as one Slurm job: every fold
# on one GPU, two at a time.
#
# Each fold trains DMIN on the 20x features and then LIPN on the 1.25x images, with HDMIL's
# recipes and the target keep rate of the cohort file, and is evaluated on the test partition
# with the strategies hdmil_threshold (the method) and hdmil_topk (the top-k tiles by LIPN's
# score at every budget). Stages already trained and folds already evaluated are skipped, so
# the job can be submitted again. Logs of each fold go to <run>/logs/.
#
# The cohort file needs the competitors block with the 1.25x images
# (the `competitors` block of cohorts/<cohort>/cohort.yaml). As in run_ixtli.sh, the folds share the job so that
# the bags are read from the file server once and then served from the page cache, which Slurm
# counts against the job's memory: DMIN reads the 20x bags (23 GB on TCGA-BRCA, 10 GB on
# CAMELYON17) and LIPN the bags and the 1.25x images (32 GB and 14 GB). Measured on an A100 with
# fold 0: a DMIN epoch takes 37-47 s on TCGA-BRCA and 15-21 s on CAMELYON17, a LIPN epoch 77 s
# (119 s with cold images) and 27 s (67 s); DMIN trains at least 70 epochs (it is saved from
# epoch 50, with patience 20) and LIPN at least 6; a fold needs 3.0 GB of RAM and 1.3 GB of GPU
# memory (plus the CUDA context); the test evaluation of a fold takes under a minute. 48G holds
# two folds and the TCGA-BRCA bags; 24G is enough for CAMELYON17.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   COHORT        cohort file with a competitors block (required)
#   IXTLI_OUTPUT  output root (required)
#   RUN           run name, default hdmil
#   SEED          seed, default 32; fold k uses SEED + k
#   MASK_RATIO    target keep rate, default the cohort file's (0.7 TCGA-BRCA, 0.6 CAMELYON17)
#   FOLDS         folds, default "0 1 2 3 4 5 6 7 8 9"
#   PARALLEL      folds at once, default 2
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   COHORT=cohorts/tcga_brca_er/cohort.yaml sbatch -J hdmil_brca scripts/slurm/run_hdmil.sh
#SBATCH --job-name=hdmil
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
set -uo pipefail

: "${COHORT:?set COHORT to a cohort file with a competitors block}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-hdmil}
SEED=${SEED:-32}
MASK=()
[ -n "${MASK_RATIO:-}" ] && MASK=(--mask-ratio "$MASK_RATIO")
read -r -a FOLD_LIST <<< "${FOLDS:-0 1 2 3 4 5 6 7 8 9}"
PARALLEL=${PARALLEL:-2}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "run $RUN  cohort $COHORT  folds ${FOLD_LIST[*]}, $PARALLEL at a time  mask ratio ${MASK_RATIO:-of the cohort file}"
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
    if ! "$PY" -m ixtli_experiments.competitors.hdmil train --cohort "$COHORT" --folds "$k" --seed "$SEED" \
            --run "$RUN" --workers 0 "${MASK[@]}" > "$LOGS/train_fold_$k.out" 2>&1 \
        || [ ! -f "$DIR/history_lipn_fold_$k.csv" ]; then
        echo "!! fold $k: training failed, see $LOGS/train_fold_$k.out"; return 1
    fi
    echo "fold $k trained $(date '+%H:%M')"
    if ! "$PY" -m ixtli_experiments.competitors.hdmil evaluate --cohort "$COHORT" --run "$RUN" --folds "$k" \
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
