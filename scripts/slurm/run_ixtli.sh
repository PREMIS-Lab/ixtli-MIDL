#!/bin/bash
# Train and evaluate ixtli on one cohort as one Slurm job: every fold on one GPU, two at a time.
#
# Each fold is trained with ixtli-train and evaluated with ixtli-evaluate twice: every strategy
# on the test partition (<run>/evaluation), and the selector's draw and top-k with random tiles
# on the validation partition (<run>/evaluation_val), where the choices of the recipe are made.
# A fold with checkpoints is not retrained and a strategy with predictions is not re-evaluated,
# so the job can be submitted again after a failure or a timeout; the trainer refuses a run name
# that holds other settings. Logs of each fold go to <run>/logs/.
#
# The folds share one job because they read the same feature bags: the first epochs read them
# from the file server, and from then on they are in the page cache of the node, which Slurm
# counts against the job's memory. Measured on TCGA-BRCA ER (CONCH v1.5 in contiguous float16,
# 23 GB): a training epoch takes about 14 minutes when the bags are read from the file server and 3 to 4
# minutes once they are cached; a fold needs 5.9 GB of RAM and 3.9 GB of GPU memory; the test
# evaluation of a fold takes about 28 minutes on one CPU. Two folds at a time keep each on one
# of the two CPUs; the memory holds two folds and the cached bags.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   COHORT        cohort file (required)
#   IXTLI_OUTPUT  output root (required)
#   SEED          seed, default 32; fold k uses SEED + k
#   RUN           run name, default ixtli_seed<SEED>
#   TRAIN_ARGS    extra ixtli-train arguments, for ablations; give such a run its own RUN
#   FOLDS         folds, default "0 1 2 3 4 5 6 7 8 9"
#   PARALLEL      folds at once, default 2
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   COHORT=cohorts/tcga_brca_er/cohort.yaml sbatch -J ixtli_brca scripts/slurm/run_ixtli.sh
#   RUN=ixtli_align0_seed32 TRAIN_ARGS="--attn-align 0" COHORT=... sbatch -J ixtli_align0 scripts/slurm/run_ixtli.sh
#SBATCH --job-name=ixtli
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out
set -uo pipefail

: "${COHORT:?set COHORT to a cohort file}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
SEED=${SEED:-32}
RUN=${RUN:-ixtli_seed${SEED}}
read -r -a EXTRA <<< "${TRAIN_ARGS:-}"
read -r -a FOLD_LIST <<< "${FOLDS:-0 1 2 3 4 5 6 7 8 9}"
PARALLEL=${PARALLEL:-2}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "run $RUN  cohort $COHORT  folds ${FOLD_LIST[*]}, $PARALLEL at a time  trainer args: ${EXTRA[*]:-none}"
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
    if ! "$PY" -m ixtli.train.ixtli --cohort "$COHORT" --folds "$k" --seed "$SEED" --run "$RUN" \
            --workers 1 "${EXTRA[@]}" > "$LOGS/train_fold_$k.out" 2>&1 \
        || [ ! -f "$DIR/checkpoints/head_fold_$k.pt" ]; then
        echo "!! fold $k: training failed, see $LOGS/train_fold_$k.out"; return 1
    fi
    echo "fold $k trained $(date '+%H:%M')"
    if ! "$PY" -m ixtli_experiments.evaluate.degradation --cohort "$COHORT" --classifier "$RUN" --folds "$k" \
            > "$LOGS/eval_fold_$k.out" 2>&1 \
        || ! "$PY" -m ixtli_experiments.evaluate.degradation --cohort "$COHORT" --classifier "$RUN" --folds "$k" \
            --partition val --out "$DIR/evaluation_val" --strategies selector_sample,selector_topk,random \
            --budgets 0,256,64,16,4 > "$LOGS/eval_val_fold_$k.out" 2>&1; then
        echo "!! fold $k: evaluation failed, see $LOGS/eval_fold_$k.out and eval_val_fold_$k.out"; return 1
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
