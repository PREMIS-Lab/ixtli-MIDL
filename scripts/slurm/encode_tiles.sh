#!/bin/bash
# Tile features of plain images (PNG) with TRIDENT patch encoders, as a Slurm array.
#
# Each array task runs scripts/encode_tiles.py on every NSHARD-th slide of SLIDES: it reads the
# image whole, cuts the tiles at the coordinates of COORDS, encodes them with the encoders of
# ENCODER and writes float16 features with their coordinates to OUT, one directory per encoder
# ({encoder} in OUT). Images already encoded are skipped, so a task can be submitted again. The
# counts at the end of each task are the check.
#
# Resources: one GPU, two CPUs (one process cutting tiles) and 40 GB per task, at most four tasks
# at once (%4). Measured on an A100 with two CPUs, on a UBC-OCEAN image of 53,143 x 39,150 pixels
# (17,788 tiles): the PNG is read in 80 s and the image takes 4 minutes, at a peak of 17.5 GB;
# the largest image of the cohort has twice as many pixels.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   IMAGES    image path with {slide_id} (required)
#   COORDS    coordinates file with {slide_id} (required)
#   SLIDES    text file of slide ids, one per line (required)
#   OUT       directory of the feature files, with {encoder} for several encoders (required)
#   ENCODER   TRIDENT patch encoders, separated by spaces, default conch_v15
#   TRIDENT   TRIDENT checkout (required)
#   PY        Python interpreter of the TRIDENT environment (required)
#   HF_HOME   Hugging Face cache with the encoder weights; the job runs offline
#   NSHARD    shards, default 25; must cover the --array indices
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   IMAGES=... COORDS=... SLIDES=... OUT=... TRIDENT=... PY=... sbatch scripts/slurm/encode_tiles.sh
#SBATCH --job-name=encode_tiles
#SBATCH --array=0-24%4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=40G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

TASK=${SLURM_ARRAY_TASK_ID:?run under sbatch --array}
NSHARD=${NSHARD:-25}
: "${IMAGES:?set IMAGES}" "${COORDS:?set COORDS}" "${SLIDES:?set SLIDES}" "${OUT:?set OUT}"
: "${TRIDENT:?set TRIDENT to a TRIDENT checkout}" "${PY:?set PY to the Python of the TRIDENT environment}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"
ENCODER=${ENCODER:-conch_v15}
echo "task $TASK/$NSHARD  encoders $ENCODER  node $(hostname)  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# shellcheck disable=SC2086
"$PY" scripts/encode_tiles.py --trident "$TRIDENT" --encoder $ENCODER \
    --images "$IMAGES" --coords "$COORDS" --slides "$SLIDES" --out "$OUT" \
    --shard "$TASK/$NSHARD" --workers 1
