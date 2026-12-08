#!/bin/bash
# Train and evaluate EAGLE (ixtli_experiments.competitors.eagle) on one cohort, one stage per Slurm array.
#
#   STAGE=ctranspath  CTransPath features of every 20x tile, from the JPEG tile files
#                     (scripts/encode_jpeg_tiles.py, TRIDENT's environment); task i of n takes
#                     every n-th slide
#   STAGE=select      CHIEF's attention logits and the embedding of every budget, per slide; task
#                     i of n takes every n-th slide
#   STAGE=train       the MLP of every budget, evaluated on the test slides; folds k with
#                     k mod n = i
#
# Each stage starts when the one before has finished (--dependency=afterok). What is written is
# skipped, so a task can be submitted again. CHIEF runs on the GPU, the MLP on the CPU.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   STAGE         ctranspath, select or train (required)
#   COHORT        cohort file with tiles_20x and features_ctranspath in its competitors block
#                 (required)
#   IXTLI_OUTPUT  output root (required for select and train)
#   WEIGHTS       directory with ctranspath.pth (in fm_v1/ctranspath/), CHIEF_pretraining.pth and
#                 timm_ctp-0.5.4/ (required)
#   TRIDENT       TRIDENT checkout (ctranspath)
#   TRIDENT_PY    Python of TRIDENT's environment (ctranspath)
#   RUN           run name, default eagle
#   SEED          seed, default 32; fold k uses SEED + k
#   PY            Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   export COHORT=cohorts/tcga_brca_er/cohort.yaml WEIGHTS=... TRIDENT=... TRIDENT_PY=...
#   C=$(STAGE=ctranspath sbatch --parsable -J eagle_ctp_brca --array=0-9%5 scripts/slurm/run_eagle.sh)
#   S=$(STAGE=select sbatch --parsable -J eagle_select_brca --array=0-1 --dependency=afterok:$C \
#       scripts/slurm/run_eagle.sh)
#   STAGE=train sbatch -J eagle_train_brca --dependency=afterok:$S scripts/slurm/run_eagle.sh
#SBATCH --job-name=eagle
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

: "${STAGE:?set STAGE to ctranspath, select or train}"
: "${COHORT:?set COHORT to a cohort file with a competitors block}"
: "${WEIGHTS:?set WEIGHTS to the directory of the CTransPath and CHIEF weights}"
RUN=${RUN:-eagle}
SEED=${SEED:-32}
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASK=${SLURM_ARRAY_TASK_COUNT:-1}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

echo "$STAGE  run $RUN  cohort $COHORT  task $TASK/$NTASK  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
case "$STAGE" in
    ctranspath)
        : "${TRIDENT:?set TRIDENT to a TRIDENT checkout}" "${TRIDENT_PY:?set TRIDENT_PY to the Python of TRIDENT}"
        read -r TILES OUT LABELS < <("$PY" -c "
import sys; sys.path.insert(0, 'src')
from ixtli import config
c = config.load_cohort('$COHORT')
print(c.competitors['tiles_20x'], c.competitors['features_ctranspath'].rsplit('/', 1)[0], c.labels)")
        PYTHONPATH="$WEIGHTS/timm_ctp-0.5.4" "$TRIDENT_PY" scripts/encode_jpeg_tiles.py --trident "$TRIDENT" \
            --weights "$WEIGHTS/fm_v1/ctranspath/ctranspath.pth" --tiles "$TILES" --out "$OUT" \
            --slides "$LABELS" --shard "$TASK/$NTASK"
        ;;
    select)
        : "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
        PYTHONPATH=src "$PY" -m ixtli_experiments.competitors.eagle select --cohort "$COHORT" --run "$RUN" --seed "$SEED" \
            --chief "$WEIGHTS/CHIEF_pretraining.pth" --shard "$TASK/$NTASK"
        ;;
    train)
        : "${IXTLI_OUTPUT:?set IXTLI_OUTPUT to the output root}"
        PYTHONPATH=src "$PY" -m ixtli_experiments.competitors.eagle train --cohort "$COHORT" --run "$RUN" --seed "$SEED" \
            --folds "$(seq "$TASK" "$NTASK" 9 | paste -sd,)" --device cpu
        ;;
    *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
echo "$STAGE task $TASK/$NTASK finished $(date)"
