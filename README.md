<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.jpg">
  <img src="docs/assets/banner-light.jpg" width="100%" alt="PREMIS lab. Ixtli: thumbnail-guided tile selection for efficient whole-slide image classification.">
</picture>

Code to reproduce the experiments of

> Pulido-Arias et al. **Ixtli: Thumbnail-Guided Tile Selection for Efficient Whole-Slide Image
> Classification.** Submitted to MIDL 2027.

Ixtli classifies a whole-slide image from a few tiles chosen on its thumbnail: a U-Net scores
every tile from the 1024 px thumbnail, k tiles are drawn from the scores, and only those tiles
are encoded and classified by an attention-MIL head. The method itself (selector, selection,
head, trainer and inference) is the **`ixtli` library, https://github.com/PREMIS-Lab/ixtli**.
This repository holds everything else the paper needs, built on that library: the cohorts and
their folds, the full-bag baselines, the competitor methods, the evaluation over tile budgets,
the statistics, the cost measurements and the scripts that write the figures and tables.

**Try it:** [huggingface.co/spaces/dpulido/ixtli](https://huggingface.co/spaces/dpulido/ixtli) runs Ixtli
(selector, H-optimus-0 and classifier) on twelve public test slides or on an uploaded slide (slides and
models: [premis-lab/ixtli-space](https://huggingface.co/datasets/premis-lab/ixtli-space)).

The paper reports four public cohorts, which this repository reproduces, and two private
cohorts, whose data are not distributed and which are left out of the code here.

| Cohort | Task | Classes | Slides | Source |
|---|---|---|---|---|
| `tcga_brca_er` | estrogen receptor status | ER-, ER+ | 1,049 | TCGA-BRCA, GDC data portal |
| `tcga_rcc` | renal cell carcinoma subtype | KIRC, KIRP, KICH | 936 | TCGA-KIRC/KIRP/KICH, GDC data portal |
| `ubc_ocean` | ovarian carcinoma subtype | HGSC, LGSC, EC, CC, MC | 497 | UBC-OCEAN challenge, Kaggle |
| `camelyon17` | lymph-node metastasis | negative, metastasis | 499 | CAMELYON17 challenge, AWS open data |

Labels and the ten folds (grouped by patient) are in `cohorts/<cohort>/`, except the UBC-OCEAN
labels, which are written from the challenge's own file (`docs/data.md`).

## Install

Python 3.11 or later and a CUDA GPU for training (the tests run on the CPU). With
[uv](https://docs.astral.sh/uv/), which installs the pinned versions of `uv.lock`:

```bash
git clone https://github.com/PREMIS-Lab/ixtli-MIDL.git
cd ixtli-MIDL
uv sync
source .venv/bin/activate
pytest                      # competitors, evaluation, plots and a synthetic end-to-end run
```

or with pip: `python -m venv .venv && source .venv/bin/activate && pip install -e . pytest seaborn`.
The `ixtli` library is installed from its repository, pinned to the commit the paper used
(`pyproject.toml`). Feature extraction runs in a separate environment with
[TRIDENT](https://github.com/mahmoodlab/TRIDENT).

## Data

Two environment variables locate everything:

```bash
export IXTLI_DATA=/path/to/data          # slides and features, read by the cohort files
export IXTLI_OUTPUT=/path/to/outputs     # every run, evaluation, statistic and cost file
```

`docs/data.md` describes, for each cohort, where to download the slides and how to lay them
out under `IXTLI_DATA`. In short:

- **TCGA-BRCA and TCGA-RCC**: `scripts/download_tcga.py` writes a manifest of the cohort's
  slides for the GDC Data Transfer Tool and links the downloaded files as
  `$IXTLI_DATA/<tcga_brca|tcga_rcc>/slides/{slide_id}.svs`.
- **CAMELYON17**: `aws s3 sync --no-sign-request s3://camelyon-dataset/CAMELYON17/images/ $IXTLI_DATA/camelyon17/slides/`
  (CC0), and the `annotations/` folder for the localisation analysis.
- **UBC-OCEAN**: `kaggle competitions download -c UBC-OCEAN` after accepting the competition's
  rules; the label table is written from its `train.csv`.

Features are CONCH v1.5 (768-d) on 256 x 256 px tiles at 20x without overlap, extracted with
TRIDENT (`scripts/extract_features.sh`; CONCH v1.5 is gated on the Hugging Face Hub, so request
access first). Each slide gets one HDF5 file with `features` and the level-0 `coords` of its
tiles. `python scripts/check_cohort.py --cohort cohorts/tcga_brca_er/cohort.yaml` checks that
a cohort file finds its inputs.

The cohort files under `cohorts/<cohort>/cohort.yaml` use `IXTLI_DATA`. Data kept elsewhere
can be described by a copy under `cohorts/local/`, which git ignores. `cohorts/<cohort>/variants/`
holds the variants that the paper's runs need: the full-bag ABMIL recipe (`abmil_nodropout`),
the 5x features (`5x`) and the Virchow2 and H-optimus-0 features (`virchow2`, `hoptimus0`).

## Reproducing the paper

Every run writes to `$IXTLI_OUTPUT/<cohort>/<run>/` (`run.yaml`, `checkpoints/`,
`history_fold_{k}.csv`, and `evaluation/` with per-fold metrics and the predictions of every
draw). Every run of the paper uses seed 32 (fold k is seeded with 32 + k). Drivers skip folds
that are already trained or evaluated, so a run can be resumed by
running the same command again. The commands below use TCGA-BRCA ER; replace the cohort file
for the others.

```bash
COHORT=cohorts/tcga_brca_er/cohort.yaml
```

### 1. Ixtli

```bash
# the recipe of the paper: T = 0.5 at inference, seed 32, ten folds, each evaluated after training
RUN=ixtli_temp05_seed32 GPUS="0 1" scripts/run_ixtli.sh $COHORT 32 --sample-temperature 0.5

# the reference of the ablations (T = 1, the trainer's default)
GPUS="0 1" scripts/run_ixtli.sh $COHORT 32
```

Each fold is trained with `ixtli-train` (from the library) and evaluated with `ixtli-evaluate`
on its test partition at every budget from 4 to 4096 tiles and with every tile, 30 draws per
slide and budget for the stochastic strategies.

### 2. Full-bag baselines

```bash
# ABMIL with gated attention on every tile, the reference of the paper, also evaluated with
# the tiles chosen by Ixtli's selector
RUN=abmil_nodropout SEED=32 SELECTOR=ixtli_temp05_seed32 GPUS="0 1" \
    scripts/run_clam.sh cohorts/tcga_brca_er/variants/abmil_nodropout.yaml

# CLAM-SB with its own recipe (the cohort file's baseline block)
SEED=32 SELECTOR=ixtli_seed32 GPUS="0 1" scripts/run_clam.sh $COHORT
```

The evaluation of a full-bag model also gives the tile-selection baselines of the paper:
random tiles (`random`), a jittered grid (`grid`), hematoxylin density (`hema_topk`,
`hema_sample`) and the model's own attention over every tile (`attention_topk`, the oracle
attention top-k, and `attention_sample`). The other MIL heads and the thumbnail CNN are trained by
`scripts/slurm/run_mil.sh` with `MODEL` set to `clam_mb`, `dsmil`, `acmil`, `transmil`,
`dtfd_mil` or `thumbnail`.

### 3. Ablations and sensitivity

Each ablation is an Ixtli run of its own name, with trainer switches after the seed, for
example `RUN=ixtli_align0_seed32 scripts/run_ixtli.sh $COHORT 32 --attn-align 0`. The runs of
the paper and their switches (against the T = 1 reference `ixtli_seed32`):

| Run | Trainer switches | What changes |
|---|---|---|
| `ixtli_noselector_seed32` | `--selector none --attn-align 0` | no selector: tiles drawn uniformly |
| `ixtli_align0_seed32` | `--attn-align 0` | no attention alignment |
| `ixtli_align03_seed32`, `ixtli_align3_seed32` | `--attn-align 0.3`, `--attn-align 3` | alignment weight |
| `ixtli_kfixed_seed32` | `--budgets fixed --attn-align 0` | one branch of 64 tiles |
| `ixtli_kdrawn_seed32` | `--budgets drawn --attn-align 0` | one budget drawn on [4, 64] |
| `ixtli_topmax_seed32` | `--top max --attn-align 0` | top branch of 64 tiles instead of the whole bag |
| `ixtli_poolsel_seed32` | `--pool selector --attn-align 0` | pooling by the score map |
| `ixtli_st_seed32` | `--relaxation st` | straight-through top-k |
| `ixtli_sinkhorn_seed32` | `--topk sinkhorn` | Sinkhorn soft top-k |
| `ixtli_tau01_seed32`, `ixtli_tau10_seed32` | `--tau 0.1 --tau-final 0.01`, `--tau 1 --tau-final 0.1` | relaxation temperature |
| `ixtli_temp2_seed32` | `--sample-temperature 2` | sampling temperature |
| `ixtli_thumb512_seed32`, `ixtli_thumb2048_seed32` | `--thumbnail-size 512`, `--thumbnail-size 2048` | thumbnail size |
| `ixtli_k16_seed32`, `ixtli_k256_seed32` | `--k 16`, `--k 256` | validation budget |
| `ixtli_clust_seed32` | `--clustering 0.43` | CLAM's instance loss |
| `ixtli_drop25_seed32` | `--dropout 0.25` | dropout in the head |
| `ixtli_clamhead_seed32` | `--clustering 0.43 --dropout 0.25` | CLAM-SB as the head |
| `ixtli_clammb_seed32`, `ixtli_dsmil_seed32`, `ixtli_acmil_seed32` | `--head clam_mb --clustering 0.43 --dropout 0.25`, `--head dsmil`, `--head acmil` | other MIL heads |

Other encoders use the cohort variants, whose runs go to their own cohort directories
(`tcga_brca_er_virchow2`, `tcga_brca_er_hoptimus0`):

```bash
RUN=ixtli_temp05_seed32 scripts/run_ixtli.sh cohorts/tcga_brca_er/variants/virchow2.yaml 32 --sample-temperature 0.5
RUN=abmil_nodropout SEED=32 scripts/run_clam.sh cohorts/tcga_brca_er/variants/virchow2_abmil_nodropout.yaml
```

### 4. Competitors

The competitors run their released recipes on the same features and folds (ADMIL, which has no
released code, the recipe of its paper). They read the inputs named in the `competitors` block
of the cohort file: the 10x and 5x feature grids aligned on the 20x tiles and the 1.25x views
(`scripts/slurm/extract_multiscale.sh`), the 20x tiles as JPEG (`scripts/slurm/tile_jpegs.sh`)
and, for EAGLE, the CTransPath features of those tiles (first stage of `run_eagle.sh`).

| Method | Module | Slurm driver | Run |
|---|---|---|---|
| ZoomMIL | `ixtli_experiments.competitors.zoommil` | `scripts/slurm/run_zoommil.sh` | `zoommil_k16`, `zoommil_k4` |
| HDMIL | `ixtli_experiments.competitors.hdmil` | `scripts/slurm/run_hdmil.sh` | `hdmil` |
| LRMIL | `ixtli_experiments.competitors.lrmil` | `scripts/slurm/run_lrmil.sh` | `lrmil` |
| ADMIL | `ixtli_experiments.competitors.admil` | `scripts/slurm/run_admil.sh` | `admil` |
| Attention sampling | `ixtli_experiments.competitors.ats` | `scripts/slurm/run_ats.sh` | `ats` |
| EAGLE | `ixtli_experiments.competitors.eagle` | `scripts/slurm/run_eagle.sh` | `eagle` |

The header of each driver lists its environment variables, stages and the resources it was
measured with.

### 5. Statistics, localisation and cost

```bash
# paired tests, bootstrap intervals and calibration at the deployment budget (256 tiles)
python scripts/result_statistics.py --cohort tcga_brca_er --groups cohorts/tcga_brca_er/labels.csv \
    --deploy 256 --out "$IXTLI_OUTPUT/stats_k256/tcga_brca_er"
python scripts/subgroup_statistics.py --cohort camelyon17 --groups cohorts/camelyon17/labels.csv \
    --centres cohorts/camelyon17/labels.csv --out "$IXTLI_OUTPUT/stats/camelyon17"

# lesions of CAMELYON17: selector scores, full-bag attention and hematoxylin against the annotations
ixtli-localisation --cohort cohorts/camelyon17/cohort.yaml --selector ixtli_seed32 \
    --attention abmil_nodropout --annotations $IXTLI_DATA/camelyon17/annotations --folds 0-9
```

The cost of every method comes from `scripts/cost_counts.py` (encoder passes),
`scripts/cost_flops.py` (FLOPs), `scripts/cost_time.py` (wall-clock time per slide from the
slide file, on one GPU or on CPU cores), `scripts/cost_segmentation.py` and
`scripts/cost_training.py`; each script's docstring gives its usage. `scripts/bcss_tissue.py`
counts the tissue that each method chooses inside the BCSS regions of TCGA-BRCA.

### 6. Figures and tables

```bash
make figures     # every script of article/: figures (PDF) next to their scripts, tables in article/tables
```

The scripts read the evaluations, statistics and cost files under `IXTLI_OUTPUT` and draw the
public cohorts; each script's docstring says which runs and files it reads. The figures of the
paper use the Quadraat Sans face, which is commercial; set `IXTLI_FONT` to a TrueType file to
use it or another face, otherwise the figures fall back to a free sans-serif. `ixtli-site`
builds a self-contained page to explore every curve of the runs listed in `site/runs.yaml`.

## Running on a Slurm cluster

`scripts/slurm/` has one batch script per experiment. They take their settings from the
environment (see each header) and carry no account or partition; give them on the command line
or through Slurm's environment, for example
`SBATCH_ACCOUNT=<account> SBATCH_PARTITION=<partition> COHORT=$COHORT sbatch scripts/slurm/run_ixtli.sh`.
Logs go to `logs/`, which must exist (`mkdir -p logs`).

## Layout

```
src/ixtli_experiments/
  competitors/           ZoomMIL, HDMIL, LRMIL, ADMIL, attention sampling and EAGLE
  evaluate/              selection strategies, degradation curves, localisation on CAMELYON17
  train/                 the baseline CLAM-SB, the other full-bag MIL heads, the thumbnail CNN
  data/multiscale.py     the 10x and 5x grids aligned on the 20x tiles
  plots/                 degradation and training curves, results page
  vendored/smooth_topk/  smooth top-1 SVM loss (MIT), the instance loss of CLAM subtyping
cohorts/                 one directory per cohort: cohort.yaml, labels, folds, variants/
scripts/                 drivers, downloads, folds, cohort check, features, cost and statistics
scripts/slurm/           the same experiments as Slurm batch scripts
article/                 the scripts that write the figures and tables of the paper
site/                    runs shown on the results page
docs/                    data sources and layout
tests/                   the competitors, the evaluation and a synthetic end-to-end run
```

## License

Apache 2.0 (`LICENSE`). The vendored smooth top-k SVM is under the MIT license
(`src/ixtli_experiments/vendored/smooth_topk/LICENSE`). The data sets keep their own terms:
TCGA under the GDC open-access policy, CAMELYON17 under CC0, UBC-OCEAN under the competition's
rules.

## Lab

Ixtli is developed at the PREMIS lab (Precision Medicine with Intelligent Systems) of the
Athinoula A. Martinos Center for Biomedical Imaging, Massachusetts General Hospital and Harvard
Medical School.

<img src="docs/assets/affiliations.png" width="100%" alt="PREMIS lab, Massachusetts General Hospital, Harvard Medical School and the Athinoula A. Martinos Center for Biomedical Imaging">
