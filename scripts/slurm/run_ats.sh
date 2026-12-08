#!/bin/bash
# Train attention sampling (ixtli_experiments.competitors.ats) on one cohort, or evaluate its trained models at
# other budgets.
#
#   EVAL_FROM unset  train one model per budget of BUDGETS (default 64,4) on the folds of the task
#                    and evaluate it on the test slides
#   EVAL_FROM=K      evaluate the trained models of budget K at every budget of BUDGETS (default the
#                    degradation curve, 4096 ... 4, and 0 for every tile), into
#                    <run>/evaluation_trained_kK
#
# Task i of n takes the folds k with k mod n = i. What is written is skipped, so a task can be
# submitted again.
#
# Measured on an A100 (PCIe, 40 GB): training takes about 1.6 hours per model and fold (30,000
# updates of 32 slides), with the bags of every slide of the folds in memory (23 GB on TCGA-BRCA
# ER). The evaluation of one model at the 12 budgets of the curve reads the
# test slides of a fold only and takes a few minutes per fold.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   COHORT        cohort file (required)
#   IXTLI_OUTPUT  output root (required)
#   RUN           run name, default ats
#   SEED          seed, default 32; fold k uses SEED + k
#   EVAL_FROM     budget of the trained models to evaluate; unset to train
#   BUDGETS       budgets, see above
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   export COHORT=cohorts/tcga_brca_er/cohort.yaml
#   sbatch -J ats_brca --array=0-9%4 --mem=48G scripts/slurm/run_ats.sh
#   EVAL_FROM=64 sbatch -J ats_from64_brca --mem=24G --time=12:00:00 scripts/slurm/run_ats.sh
#SBATCH --job-name=ats
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

: "${COHORT:?set COHORT to a cohort file}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-ats}
SEED=${SEED:-32}
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASK=${SLURM_ARRAY_TASK_COUNT:-1}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

FOLDS=$(seq "$TASK" "$NTASK" 9 | paste -sd,)
if [ -n "${EVAL_FROM:-}" ]; then
    BUDGETS=${BUDGETS:-4096,2048,1024,512,256,128,64,32,16,8,4,0}
    MODE=(--evaluate-trained "$EVAL_FROM")
else
    BUDGETS=${BUDGETS:-64,4}
    MODE=()
fi
echo "ats  run $RUN  cohort $COHORT  folds $FOLDS  ${MODE[*]+${MODE[*]}}  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
"$PY" -m ixtli_experiments.competitors.ats --cohort "$COHORT" --run "$RUN" --seed "$SEED" --folds "$FOLDS" \
    --budgets "$BUDGETS" ${MODE[@]+"${MODE[@]}"}
echo "ats folds $FOLDS ${MODE[*]+${MODE[*]}} finished $(date)"
