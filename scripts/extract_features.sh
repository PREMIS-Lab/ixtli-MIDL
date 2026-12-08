#!/bin/bash
# Tissue segmentation, tiling and CONCH v1.5 features of a directory of whole-slide images.
#
# Runs TRIDENT (https://github.com/mahmoodlab/TRIDENT) with the settings of the paper:
# tissue segmented with the HEST segmenter, 256 x 256 px tiles at 20x without overlap, and
# CONCH v1.5 features (768-d). TRIDENT writes one .h5 per slide with the datasets features
# and coords (level-0 coordinates of the tiles' top-left corners) to
#
#   JOB_DIR/20x_256px_0px_overlap/features_conch_v15/{slide_id}.h5
#
# which is the features path of the cohort files. CONCH v1.5 is a gated model on the
# Hugging Face Hub; log in with an account that has access before the first run.
#
# Environment:
#   TRIDENT   TRIDENT checkout (required); the script runs from there
#   PY        Python interpreter of TRIDENT's environment, default python
#   GPU       GPU index, default 0
#
# Usage:
#   TRIDENT=/path/to/TRIDENT scripts/extract_features.sh WSI_DIR JOB_DIR [TRIDENT ARGS...]
set -euo pipefail
WSI_DIR=$(realpath "${1:?usage: extract_features.sh WSI_DIR JOB_DIR [TRIDENT ARGS...]}")
JOB_DIR=$(realpath -m "${2:?usage: extract_features.sh WSI_DIR JOB_DIR [TRIDENT ARGS...]}")
shift 2
: "${TRIDENT:?set TRIDENT to a TRIDENT checkout}"
PY=${PY:-python}
cd "$TRIDENT"
"$PY" run_batch_of_slides.py \
    --task all \
    --wsi_dir "$WSI_DIR" \
    --job_dir "$JOB_DIR" \
    --segmenter hest \
    --patch_encoder conch_v15 \
    --mag 20 --patch_size 256 --overlap 0 \
    --batch_size 64 \
    --gpu "${GPU:-0}" \
    "$@"
