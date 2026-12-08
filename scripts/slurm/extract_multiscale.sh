#!/bin/bash
# Tile features at 10x and 5x on grids aligned with the 20x tiles, and the 1.25x view of every
# 20x tile, as a Slurm array: the inputs of ZoomMIL, HDMIL and CLAM-SB on 5x tiles.
#
# Each array task takes every NSHARD-th slide of SLIDES and
#   1. derives, from the 20x tiles in SOURCE, the 10x and 5x cells that hold at least one 20x
#      tile (a 10x tile covers 2 x 2 tiles at 20x, a 5x tile 4 x 4, from the same origin) and,
#      with LOWRES=1, reads the 16 x 16 px view at 1.25x of every 20x tile from the slide
#      (scripts/multiscale_coords.py, CPU only, about a second per slide);
#   2. encodes the 10x and 5x tiles with ENCODER, read from the slide by TRIDENT's patcher at
#      their magnification (scripts/encode_wsi_tiles.py).
# Everything goes to the cohort data directory DATA:
#
#   DATA/coords_10x/{slide_id}.h5                      coords (TRIDENT layout and attributes)
#   DATA/coords_5x/{slide_id}.h5
#   DATA/features_<ENCODER>_10x_fp16/{slide_id}.h5     features (float16) and coords
#   DATA/features_<ENCODER>_5x_fp16/{slide_id}.h5
#   DATA/images_1.25x/{slide_id}.h5                    images (uint8, N x 16 x 16 x 3) and the
#                                                      20x coords, in the order of SOURCE
#
# every dataset stored contiguously. Files that exist are skipped and each file is written under
# a temporary name and renamed, so a task can be submitted again and continues where it stopped.
# A slide without 20x tiles or without a slide file is reported and left out; the counts at the
# end of each task are the check, and scripts/multiscale_coords.py --check verifies alignment.
#
# Resources: one GPU, two CPUs (two tile readers) and 16 GB per task, at most eight tasks at
# once (%8). Measured on an A100 with two CPUs on 10 TCGA-BRCA and 8 CAMELYON17 slides, the job
# is bound by tile reading: 84 tiles/s at 10x and 44 at 5x on TCGA-BRCA (a 5x tile is a 512 px
# read on the 10x level of a 40x SVS), 88 and 83 on CAMELYON17, at a peak of 2.8 GB of GPU
# memory and 3.3 GB of host memory; the 1.25x images take about a second per slide and CONCH
# v1.5 loads in 5 to 10 s. A slide has about 0.26 times as many 10x tiles and 0.07 times as
# many 5x tiles as 20x tiles. TCGA-BRCA (1,049 slides; 4.0 M tiles at 10x, 1.1 M at 5x) takes
# about 20 GPU-hours, 40 shards of about 30 minutes, and writes about 20 GB (12 GB of them the
# 1.25x images); CAMELYON17 (499 slides with tiles; 1.8 M and 0.5 M) about 7.5 GPU-hours and
# 9 GB, 20 shards (NSHARD=20, --array=0-19%8) of about 25 minutes.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   SLIDES    CSV with a slide_id column, e.g. cohorts/camelyon17/labels.csv (required)
#   SOURCE    20x feature file with {slide_id}, the cohort's features path (required)
#   WSI       slide path with {slide_id} (required)
#   DATA      cohort data directory for the outputs (required)
#   TRIDENT   TRIDENT checkout (required)
#   PY        Python interpreter of TRIDENT's environment (required)
#   HF_HOME   Hugging Face cache; the job runs offline
#   ENCODER   TRIDENT patch encoder, default conch_v15
#   MAGS      magnifications of the coarser grids, default "10 5"
#   LOWRES    1 to write the 1.25x images, default 1
#   NSHARD    shards, default 40; must cover the --array indices
#   BATCH     tiles per forward pass, default 64
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   SLIDES=... SOURCE=... WSI=... DATA=... TRIDENT=... PY=... sbatch scripts/slurm/extract_multiscale.sh
#   ... sbatch --array=3,7 scripts/slurm/extract_multiscale.sh             # given shards
#   scontrol update JobId=<array job> ArrayTaskThrottle=4                  # fewer at once
#SBATCH --job-name=ixtli_multiscale
#SBATCH --array=0-39%8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

TASK=${SLURM_ARRAY_TASK_ID:?run under sbatch --array}
NSHARD=${NSHARD:-40}
ENCODER=${ENCODER:-conch_v15}
MAGS=${MAGS:-10 5}
: "${SLIDES:?set SLIDES}" "${SOURCE:?set SOURCE}" "${WSI:?set WSI}" "${DATA:?set DATA}"
: "${TRIDENT:?set TRIDENT to a TRIDENT checkout}" "${PY:?set PY to the Python of the TRIDENT environment}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1
cd "${SLURM_SUBMIT_DIR:-.}"
echo "task $TASK/$NSHARD  encoder $ENCODER  mags $MAGS  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

LOW=()
if [ "${LOWRES:-1}" = 1 ]; then LOW=(--wsi "$WSI"); fi
# shellcheck disable=SC2086
"$PY" scripts/multiscale_coords.py --source "$SOURCE" --slides "$SLIDES" --out "$DATA" \
    --mags $MAGS --shard "$TASK/$NSHARD" ${LOW[@]+"${LOW[@]}"}

TAGS=()
for m in $MAGS; do TAGS+=("${m}x"); done
"$PY" scripts/encode_wsi_tiles.py --trident "$TRIDENT" --encoder "$ENCODER" --wsi "$WSI" \
    --coords "$DATA/coords_{mag}/{slide_id}.h5" --out "$DATA/features_${ENCODER}_{mag}_fp16" \
    --mags "${TAGS[@]}" --slides "$SLIDES" --shard "$TASK/$NSHARD" --batch "${BATCH:-64}"
echo "task $TASK finished $(date)"
