#!/bin/bash
# Train and evaluate LRMIL's slide-level distillation (ixtli_experiments.competitors.lrmil) on one cohort.
#
# STAGE=teacher trains the teacher MIL on the 20x features of the folds of this task and keeps
# its attention for the students; STAGE=student trains the students on the 5x and 10x features
# of the same folds and evaluates them. Submitted as arrays of n tasks, task i takes the folds
# k with k mod n = i, and the students of task i start when the teacher of task i has finished
# (--dependency=aftercorr). Folds with predictions are skipped, so a task can be submitted again.
#
# Each task reads the bags of its magnification into memory once: 23 GB at 20x on TCGA-BRCA ER, 6 GB
# at 10x and 2 GB at 5x. The reads also fill the page cache,
# which Slurm counts against the job's memory.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   STAGE         teacher or student (required)
#   COHORT        cohort file with a competitors block (required)
#   IXTLI_OUTPUT  output root (required)
#   RUN           run name, default lrmil
#   SEED          seed, default 32; fold k uses SEED + k
#   LOW           magnifications of the students, default 5x,10x
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   export COHORT=cohorts/tcga_brca_er/cohort.yaml
#   T=$(STAGE=teacher sbatch --parsable -J lrmil_teacher_brca --array=0-1 --mem=56G scripts/slurm/run_lrmil.sh)
#   STAGE=student sbatch -J lrmil_student_brca --array=0-1 --mem=24G --dependency=aftercorr:$T \
#       scripts/slurm/run_lrmil.sh
#SBATCH --job-name=lrmil
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

: "${STAGE:?set STAGE to teacher or student}"
: "${COHORT:?set COHORT to a cohort file with a competitors block}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-lrmil}
SEED=${SEED:-32}
LOW=${LOW:-5x,10x}
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASK=${SLURM_ARRAY_TASK_COUNT:-1}
FOLDS=$(seq "$TASK" "$NTASK" 9 | paste -sd,)
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "$STAGE  run $RUN  cohort $COHORT  folds $FOLDS  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
"$PY" -m ixtli_experiments.competitors.lrmil "$STAGE" --cohort "$COHORT" --run "$RUN" --seed "$SEED" --folds "$FOLDS" \
    --low "$LOW"
echo "$STAGE folds $FOLDS finished $(date)"
