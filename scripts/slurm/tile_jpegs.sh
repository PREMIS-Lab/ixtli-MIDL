#!/bin/bash
# The 20x tiles of a cohort's slides as 224 px JPEG images (scripts/tile_jpegs.py), the input of
# ADMIL's PriorNet, as a CPU-only Slurm array: task i of n takes every n-th slide of the cohort's
# label table, and its CPUs read one slide each.
#
# Measured with one CPU per slide: 88 to 97 tiles per second, and 12 KB per tile at
# quality 90 (108 MB for a slide of 8,761 tiles). TCGA-BRCA ER (1,049 slides, 13.7 M tiles) is
# about 40 CPU-hours and 170 GB. Files that exist are skipped, so a task can be submitted again.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   COHORT   cohort file with the slides' wsi path (required)
#   OUT      output path with {slide_id}, the tiles_20x of the cohort's competitors block (required)
#   PY       Python interpreter, default .venv/bin/python
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   COHORT=cohorts/tcga_brca_er/cohort.yaml \
#   OUT='/data/tcga_brca/tiles_20x_224_jpeg/{slide_id}.h5' sbatch -J tiles_brca scripts/slurm/tile_jpegs.sh
#SBATCH --job-name=tile_jpegs
#SBATCH --array=0-19
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

: "${COHORT:?set COHORT to a cohort file}"
: "${OUT:?set OUT to the output path with {slide_id}}"
TASK=${SLURM_ARRAY_TASK_ID:-0}
NTASK=${SLURM_ARRAY_TASK_COUNT:-1}
cd "${SLURM_SUBMIT_DIR:-.}"
PY=${PY:-.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1

echo "task $TASK/$NTASK  cohort $COHORT  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
"$PY" scripts/tile_jpegs.py --cohort "$COHORT" --out "$OUT" --shard "$TASK/$NTASK"
echo "task $TASK finished $(date)"
