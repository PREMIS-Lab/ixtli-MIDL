#!/bin/bash
# Train and evaluate ADMIL (ixtli_experiments.competitors.admil) on one cohort, one stage per Slurm array.
#
#   STAGE=teacher   the full-bag ABMIL on the 20x features; task i of n takes the folds k with
#                   k mod n = i
#   STAGE=priornet  PriorNet on the 20x tile images, from the teacher of the same fold; one fold
#                   per task (--array=0-9)
#   STAGE=score     every tile of every slide scored by the PriorNet of every fold; task i of n
#                   takes every n-th slide
#   STAGE=student   the ABMIL students on the features of the top K tiles, evaluated on the test
#                   slides; folds as for the teacher
#
# Each stage starts when the one before has finished (--dependency=afterok). What is written is
# skipped and PriorNet resumes from its last epoch, so a task can be submitted again.
#
# Measured on an A100 (40 GB): a PriorNet step on a sample of 1,300 tiles takes 1.1 s at a peak
# of 5.6 GB of GPU memory, so an epoch on TCGA-BRCA ER (839 training slides, M about 1,300)
# takes about 16 minutes and the 20 epochs about 5.5 hours. The sample of a fold is held in
# memory as JPEG: about 15 GB on TCGA-BRCA ER. Scoring with the ten PriorNets runs at about
# 800 tiles per second: about 5 hours on TCGA-BRCA ER (13.7 M tiles), before the split into
# tasks. The teacher and the students read the bags of every slide into memory (23 GB on
# TCGA-BRCA ER).
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   STAGE         teacher, priornet, score or student (required)
#   COHORT        cohort file with tiles_20x in its competitors block (required)
#   IXTLI_OUTPUT  output root (required)
#   RUN           run name, default admil
#   SEED          seed, default 32; fold k uses SEED + k
#   BUDGETS       budgets K of the students, default the degradation curve (4096 ... 4)
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   export COHORT=cohorts/tcga_brca_er/cohort.yaml
#   T=$(STAGE=teacher sbatch --parsable -J admil_teacher_brca --array=0-1 --mem=56G scripts/slurm/run_admil.sh)
#   P=$(STAGE=priornet sbatch --parsable -J admil_priornet_brca --array=0-9 --mem=32G \
#       --dependency=afterok:$T scripts/slurm/run_admil.sh)
#   S=$(STAGE=score sbatch --parsable -J admil_score_brca --array=0-9 --mem=16G \
#       --dependency=afterok:$P scripts/slurm/run_admil.sh)
#   STAGE=student sbatch -J admil_student_brca --array=0-1 --mem=56G --dependency=afterok:$S \
#       scripts/slurm/run_admil.sh
#SBATCH --job-name=admil
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=3-00:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

: "${STAGE:?set STAGE to teacher, priornet, score or student}"
: "${COHORT:?set COHORT to a cohort file with a competitors block}"
: "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
RUN=${RUN:-admil}
SEED=${SEED:-32}
BUDGETS=${BUDGETS:-4096,2048,1024,512,256,128,64,32,16,8,4}
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASK=${SLURM_ARRAY_TASK_COUNT:-1}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

case "$STAGE" in
    score) PART=(--folds 0-9 --shard "$TASK/$NTASK") ;;
    *) PART=(--folds "$(seq "$TASK" "$NTASK" 9 | paste -sd,)") ;;
esac
echo "$STAGE  run $RUN  cohort $COHORT  ${PART[*]}  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
"$PY" -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
"$PY" -m ixtli_experiments.competitors.admil "$STAGE" --cohort "$COHORT" --run "$RUN" --seed "$SEED" \
    --budgets "$BUDGETS" "${PART[@]}"
echo "$STAGE ${PART[*]} finished $(date)"
