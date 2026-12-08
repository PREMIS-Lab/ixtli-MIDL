#!/bin/bash
# Tile features of a cohort with other encoders, at the tiles of its features, as a Slurm array.
#
# Each array task takes every NSHARD-th slide of SLIDES and runs scripts/encode_wsi_tiles.py with
# the encoders of ENCODER on the coordinates of COORDS, the cohort's 20x feature files, so that
# every encoder sees the same tiles. Each tile is read once and given to every encoder. Features
# go to OUT, one directory per encoder:
#
#   OUT with {encoder} replaced, /{slide_id}.h5         features (float16) and coords
#
# Files that exist are skipped and each file is written under a temporary name and renamed, so a
# task can be submitted again and continues where it stopped. A slide without a slide file or
# without coordinates is reported and left out; the counts at the end of each task are the check.
#
# Resources: one GPU, two CPUs (two tile readers) and 24 GB per task. Measured on an A100
# with two readers, on a TCGA-BRCA slide of 3,611 tiles at 40x: Virchow2 and H-optimus-0
# together encode 100 tiles/s, the rate of either alone (the job is bound by tile reading), at
# a peak of 7.6 GB of GPU memory, after about 80 s to load both models. TCGA-RCC (13.8 million
# tiles) is then about 38 GPU-hours for both encoders, 40 shards of about an hour; CAMELYON17
# (6.7 million) about 19.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   ENCODER   TRIDENT patch encoders, separated by spaces, default "virchow2 hoptimus0"
#   SLIDES    CSV with a slide_id column, e.g. cohorts/tcga_rcc/labels.csv (required)
#   COORDS    20x feature file with {slide_id}, the cohort's features path (required)
#   WSI       slide path with {slide_id} (required)
#   OUT       feature directory with {encoder} (required)
#   TRIDENT   TRIDENT checkout (required)
#   PY        Python interpreter of TRIDENT's environment (required)
#   HF_HOME   Hugging Face cache with the encoder weights; the job runs offline
#   NSHARD    shards, default 40; must cover the --array indices
#   BATCH     tiles per forward pass, default 64
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   SLIDES=... COORDS=... WSI=... OUT='.../features_{encoder}_fp16' TRIDENT=... PY=... \
#       sbatch --array=0-39%4 scripts/slurm/encode_wsi_tiles.sh
#SBATCH --job-name=encode_wsi_tiles
#SBATCH --array=0-39%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

TASK=${SLURM_ARRAY_TASK_ID:?run under sbatch --array}
NSHARD=${NSHARD:-40}
ENCODER=${ENCODER:-virchow2 hoptimus0}
: "${SLIDES:?set SLIDES}" "${COORDS:?set COORDS}" "${WSI:?set WSI}" "${OUT:?set OUT}"
: "${TRIDENT:?set TRIDENT to a TRIDENT checkout}" "${PY:?set PY to the Python of the TRIDENT environment}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"
echo "task $TASK/$NSHARD  encoders $ENCODER  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
"$PY" scripts/encode_wsi_tiles.py --trident "$TRIDENT" --encoder $ENCODER --wsi "$WSI" \
    --coords "$COORDS" --out "$OUT" --mags 20x --slides "$SLIDES" --shard "$TASK/$NSHARD" \
    --batch "${BATCH:-64}"
echo "task $TASK finished $(date)"
