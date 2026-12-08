#!/bin/bash
# Tile features of a cohort with another encoder, on the tiles it already has, as a Slurm array.
#
# Each array task takes every NSHARD-th slide of SLIDES and runs TRIDENT's feature step with
# ENCODER on the coordinates under JOB_DIR/20x_256px_0px_overlap/patches/, the tiles of the
# CONCH v1.5 features (scripts/extract_features.sh). Every encoder then sees the same tiles.
# A slide without coordinates or without a WSI stops the task before the GPU is used.
# Features go to
#
#   JOB_DIR/20x_256px_0px_overlap/features_<ENCODER>/{slide_id}.h5
#
# with the datasets features and coords, the layout of the cohort files. TRIDENT skips a slide
# whose features exist, so a resubmitted task continues where it stopped. TRIDENT also locks a
# slide while it works on it: a cancelled task leaves the lock behind and a later run skips
# that slide without an error, and --skip_errors makes a failed slide look finished. The count
# at the end of each task is therefore the check, not the exit code.
#
# Resources are kept small so the job does not hold CPUs that other users' GPU jobs need: one
# GPU, two CPUs and 16 GB per task, and at most eight tasks at once (%8). TRIDENT would start
# reader processes for most cores of the node; run_trident.py runs one per allocated CPU.
# Measured on an A100 with two CPUs, on a TCGA-BRCA slide of 15,041 tiles: Virchow2 155 s at a
# peak of 5.8 GB, H-optimus-0 142 s at 9.8 GB, plus about a minute to load the model. The
# 15.5 million tiles of TCGA-BRCA are then about 45 GPU-hours per encoder, 40 shards of a bit
# over an hour each on an A100; the RTX cards are slower, well within the time limit.
#
# Environment (the script takes no arguments; sbatch forwards the environment):
#   ENCODER   TRIDENT patch encoder: virchow2 (2560-d), hoptimus0 (1536-d), ... (required)
#   SLIDES    CSV with a slide_id column, e.g. cohorts/tcga_brca_er/labels.csv (required)
#   WSI_DIR   directory of the slides, named {slide_id}.<ext> (required)
#   JOB_DIR   TRIDENT job directory that holds the coordinates (required)
#   TRIDENT   TRIDENT checkout (required)
#   PY        Python interpreter of TRIDENT's environment (required)
#   HF_HOME   Hugging Face cache with the encoder weights; the job runs offline
#   NSHARD    shards, default 40; must cover the --array indices
#
# Usage, from the repository root on a login node:
#   mkdir -p logs
#   ENCODER=virchow2 SLIDES=... WSI_DIR=... JOB_DIR=... sbatch scripts/slurm/extract_features.sh
#   ENCODER=virchow2 ... sbatch --array=3,7 scripts/slurm/extract_features.sh   # given shards
#   sbatch -p <A100 partition> ...                                             # A100 only
#   scontrol update JobId=<array job> ArrayTaskThrottle=4                      # fewer at once
#SBATCH --job-name=ixtli_feat
#SBATCH --array=0-39%8
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=8:00:00
#SBATCH --output=logs/%x_%a_%A.out
#SBATCH --error=logs/%x_%a_%A.out
set -euo pipefail

TASK=${SLURM_ARRAY_TASK_ID:?run under sbatch --array}
NSHARD=${NSHARD:-40}
: "${ENCODER:?set ENCODER, e.g. virchow2 or hoptimus0}"
: "${TRIDENT:?set TRIDENT to a TRIDENT checkout}"
: "${PY:?set PY to the Python of the TRIDENT environment}"
SLIDES=$(realpath "${SLIDES:?set SLIDES to a CSV with a slide_id column}")
WSI_DIR=$(realpath "${WSI_DIR:?set WSI_DIR to the directory of the slides}")
JOB_DIR=$(realpath "${JOB_DIR:?set JOB_DIR to the TRIDENT job directory}")
# Under sbatch, $0 is Slurm's copy of the script, so the runner is found from the submission
# directory, the repository root.
RUNNER=${SLURM_SUBMIT_DIR:-$(realpath "$(dirname "$0")/../..")}/scripts/slurm/run_trident.py
COORDS=20x_256px_0px_overlap
FEATS=$JOB_DIR/$COORDS/features_$ENCODER
export HF_HUB_OFFLINE=1

echo "task $TASK/$NSHARD  encoder $ENCODER  node $(hostname)  cpus ${SLURM_CPUS_PER_TASK:-?}  $(date)"
mkdir -p "$JOB_DIR/shards"
LIST=$JOB_DIR/shards/${ENCODER}_${TASK}.csv

# The shard is every NSHARD-th slide of the sorted list, so a re-run of a task covers the
# same slides.
"$PY" - "$SLIDES" "$WSI_DIR" "$JOB_DIR/$COORDS/patches" "$TASK" "$NSHARD" "$LIST" <<'EOF'
import csv, os, sys
slides, wsi_dir, patches, task, nshard, out = sys.argv[1:]
task, nshard = int(task), int(nshard)
with open(slides) as fh:
    ids = sorted({r['slide_id'] for r in csv.DictReader(fh)})
files = {os.path.splitext(f)[0]: f for f in os.listdir(wsi_dir)}
mine = ids[task::nshard]
no_wsi = [s for s in mine if s not in files]
no_coords = [s for s in mine if not os.path.exists(f'{patches}/{s}_patches.h5')]
if no_wsi or no_coords:
    sys.exit(f'{len(no_wsi)} slides without a WSI and {len(no_coords)} without coordinates, '
             f'first {(no_wsi + no_coords)[0]}')
with open(out, 'w') as fh:
    fh.write('wsi\n')
    fh.writelines(f'{files[s]}\n' for s in mine)
print(f'shard {task}/{nshard}: {len(mine)} of {len(ids)} slides')
EOF

# TRIDENT is imported from its own checkout, so it runs from there. Building the encoder
# first makes a missing checkpoint or dependency fail in seconds.
cd "$TRIDENT"
"$PY" - "$ENCODER" <<'EOF'
import sys
import timm
from trident.patch_encoder_models.load import encoder_factory
print(f'preflight ok  timm {timm.__version__}  encoder {type(encoder_factory(sys.argv[1])).__name__}')
EOF
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

"$PY" "$RUNNER" \
    --task feat \
    --wsi_dir "$WSI_DIR" \
    --job_dir "$JOB_DIR" \
    --custom_list_of_wsis "$LIST" \
    --coords_dir "$COORDS" \
    --patch_encoder "$ENCODER" \
    --mag 20 --patch_size 256 --overlap 0 \
    --batch_size 64 \
    --gpu 0 \
    --skip_errors

echo "task $TASK finished $(date)"
"$PY" - "$LIST" "$FEATS" <<'EOF'
import os, sys
lst, feats = sys.argv[1:]
names = [os.path.splitext(l.strip())[0] for l in open(lst).readlines()[1:] if l.strip()]
done = [n for n in names if os.path.exists(f'{feats}/{n}.h5')]
print(f'this shard: {len(names)} slides, {len(done)} with features')
for n in sorted(set(names) - set(done)):
    print(f'  no features: {n}')
locks = [f for f in os.listdir(feats) if f.endswith('.lock')] if os.path.isdir(feats) else []
if locks:
    print(f'  {len(locks)} lock files under {feats}, stale if no task is running')
EOF
