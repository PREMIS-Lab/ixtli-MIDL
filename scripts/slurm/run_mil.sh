#!/bin/bash
# Train and evaluate a full-bag MIL baseline or the thumbnail-only classifier on one cohort as
# one Slurm job: every fold on one GPU, two at a time.
#
# MODEL picks the trainer: clam_mb (ixtli_experiments.train.clam, CLAM's recipe from the cohort file),
# dsmil, acmil, transmil or dtfd_mil (ixtli_experiments.train.mil, each with its paper's recipe), or
# thumbnail (ixtli_experiments.train.thumbnail, which writes its own test predictions). Each trained fold
# is evaluated on the test partition with every strategy the model supports; with SELECTOR set
# to an ixtli run, also with that run's selector choosing the tiles. Folds already trained or
# evaluated are skipped, so the job can be submitted again. Logs of each fold go to <run>/logs/.
#
# As in run_ixtli.sh, the folds share the job so that the feature bags are read from the file
# server once and then served from the page cache, which Slurm counts against the job's memory.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   MODEL         clam_mb, dsmil, acmil, transmil, dtfd_mil or thumbnail (required)
#   COHORT        cohort file (required)
#   IXTLI_OUTPUT  output root (required)
#   RUN           run name, default MODEL
#   SEED          seed, default 32; fold k uses SEED + k
#   SELECTOR      ixtli run whose selector is paired with the model (optional)
#   FOLDS         folds, default "0 1 2 3 4 5 6 7 8 9"
#   PARALLEL      folds at once, default 2
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   MODEL=dsmil COHORT=cohorts/tcga_brca_er/cohort.yaml sbatch -J dsmil_brca scripts/slurm/run_mil.sh
#SBATCH --job-name=mil
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
set -uo pipefail

: "${MODEL:?set MODEL to clam_mb, dsmil, acmil, transmil, dtfd_mil or thumbnail}"
: "${COHORT:?set COHORT to a cohort file}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-$MODEL}
SEED=${SEED:-32}
SELECTOR=${SELECTOR:-}
read -r -a FOLD_LIST <<< "${FOLDS:-0 1 2 3 4 5 6 7 8 9}"
PARALLEL=${PARALLEL:-2}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

case $MODEL in
    clam_mb) TRAIN=(-m ixtli_experiments.train.clam --model clam_mb --workers 0); DONE=history ;;
    dsmil|acmil|transmil|dtfd_mil) TRAIN=(-m ixtli_experiments.train.mil --model "$MODEL" --workers 0); DONE=history ;;
    thumbnail) TRAIN=(-m ixtli_experiments.train.thumbnail --workers 1); DONE=metrics ;;
    *) echo "unknown MODEL $MODEL"; exit 2 ;;
esac

echo "run $RUN  model $MODEL  cohort $COHORT  folds ${FOLD_LIST[*]}, $PARALLEL at a time  selector ${SELECTOR:-none}"
echo "node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" \
    || exit 3
DIR=$("$PY" -c 'import sys; from ixtli import config
print(config.run_dir(config.output_root(), config.load_cohort(sys.argv[1]), sys.argv[2]))' "$COHORT" "$RUN") \
    || exit 3
LOGS=$DIR/logs
mkdir -p "$LOGS"

fold(){  # FOLD
    local k=$1 marker
    [ "$DONE" = history ] && marker=$DIR/history_fold_$k.csv || marker=$DIR/evaluation/fold_${k}_metrics.csv
    # The data loader reads in the main process: one CPU per fold.
    if ! "$PY" "${TRAIN[@]}" --cohort "$COHORT" --folds "$k" --seed "$SEED" --run "$RUN" \
            > "$LOGS/train_fold_$k.out" 2>&1 || [ ! -f "$marker" ]; then
        echo "!! fold $k: training failed, see $LOGS/train_fold_$k.out"; return 1
    fi
    echo "fold $k trained $(date '+%H:%M')"
    [ "$MODEL" = thumbnail ] && return 0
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
