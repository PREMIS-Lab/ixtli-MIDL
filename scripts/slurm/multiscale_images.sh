#!/bin/bash
# The inputs of the competitor methods from plain images (PNG), as a Slurm array: the 10x and 5x
# features (GPU), and the 1.25x views and JPEG tiles (CPU only) of scripts/multiscale_images.py.
#
# Each array task takes every NSHARD-th image of SLIDES, reads each image once and writes what
# is asked of it to the cohort data directory DATA:
#
#   ENCODER set   DATA/features_<ENCODER>_10x_fp16/ and DATA/features_<ENCODER>_5x_fp16/
#   LOWRES=1      DATA/images_1.25x/
#   JPEG=1        DATA/tiles_20x_224_jpeg/
#
# Files that exist are skipped, so a task can be submitted again and continues where it stopped.
# The counts at the end of each task are the check.
#
# Resources: one image is held in memory at a time, decoded whole. Measured on a
# UBC-OCEAN image of 53,143 x 39,150 pixels (17,788 tiles), read in about a minute: the 10x and
# 5x features with CONCH v1.5 on an A100 take 130 s for the image, the 1.25x views and JPEG
# tiles 95 s, each at a peak of 10 GB of host memory; the largest image of the cohort has twice
# as many pixels. The 497 images of UBC-OCEAN (5.8 million tiles) are then about 12 GPU-hours
# for the features and 9 CPU-hours for the 1.25x views and JPEG tiles (18 KB per tile, 106 GB).
# The script asks for the CPU partition; a run with ENCODER asks for a GPU on the command line.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   SLIDES    text file of image ids, one per line, or a CSV with a slide_id column (required)
#   SOURCE    20x feature file with {slide_id}, the cohort's features path (required)
#   IMAGES    image path with {slide_id} (required)
#   DATA      cohort data directory for the outputs (required)
#   ENCODER   TRIDENT patch encoder of the 10x and 5x features; unset for none
#   LOWRES    1 to write the 1.25x views, default 0
#   JPEG      1 to write the JPEG tiles, default 0
#   TRIDENT   TRIDENT checkout (required with ENCODER)
#   PY        Python interpreter, that of TRIDENT's environment with ENCODER (required)
#   HF_HOME   Hugging Face cache with the encoder weights; the job runs offline
#   NSHARD    shards, default 25; must cover the --array indices
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   LOWRES=1 JPEG=1 SLIDES=... SOURCE=... IMAGES=... DATA=... PY=... \
#       sbatch -J images_ubc --array=0-24%4 scripts/slurm/multiscale_images.sh
#   ENCODER=conch_v15 SLIDES=... SOURCE=... IMAGES=... DATA=... TRIDENT=... PY=... \
#       sbatch -J multiscale_ubc --array=0-24%1 --partition=<gpu partition> \
#       --gres=gpu:1 scripts/slurm/multiscale_images.sh
#SBATCH --job-name=multiscale_images
#SBATCH --array=0-24%4
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

TASK=${SLURM_ARRAY_TASK_ID:?run under sbatch --array}
NSHARD=${NSHARD:-25}
: "${SLIDES:?set SLIDES}" "${SOURCE:?set SOURCE}" "${IMAGES:?set IMAGES}" "${DATA:?set DATA}"
: "${PY:?set PY to a Python interpreter}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"
ARGS=()
if [ -n "${ENCODER:-}" ]; then
    : "${TRIDENT:?set TRIDENT to a TRIDENT checkout}"
    ARGS+=(--encoder "$ENCODER" --trident "$TRIDENT")
fi
if [ "${LOWRES:-0}" = 1 ]; then ARGS+=(--lowres); fi
if [ "${JPEG:-0}" = 1 ]; then ARGS+=(--jpeg); fi
echo "task $TASK/$NSHARD  ${ARGS[*]}  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
if [ -n "${ENCODER:-}" ]; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; fi
"$PY" scripts/multiscale_images.py --source "$SOURCE" --images "$IMAGES" --slides "$SLIDES" \
    --out "$DATA" --shard "$TASK/$NSHARD" "${ARGS[@]}"
echo "task $TASK finished $(date)"
