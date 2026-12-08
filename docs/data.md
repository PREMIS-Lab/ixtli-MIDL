<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/data-dark.jpg">
  <img src="assets/data-light.jpg" width="100%" alt="Ixtli documentation. Cohorts and inputs: where each public cohort comes from and how to prepare it.">
</picture>

Each cohort has a directory under `cohorts/` with a `cohort.yaml`. A cohort needs:

- **a label table**, a CSV with `slide_id`, `label` (an index into the cohort's `classes`)
  and `case_id` (the patient, used to group the folds);
- **folds**, `splits_{k}.csv` files with the columns `train`, `val` and `test`, each a
  list of slide ids (`scripts/make_splits.py` writes them, grouped by patient and
  stratified by label);
- **features**, one HDF5 file per slide with the tile features under `features`
  ([N, D]) and the level-0 coordinates of the tiles' top-left corners under `coords`
  ([N, 2]);
- **an image** of each slide from which the thumbnail is read: a whole-slide image read
  with OpenSlide, or, for cohorts stored as images, a thumbnail or the full image. In the
  second case the level-0 size of the image is read from the `level_dim` attribute of the
  `coords` dataset.

The cohort files name their inputs under `IXTLI_DATA`, the root of the data:

```
$IXTLI_DATA/tcga_brca/slides/{slide_id}.svs                TCGA-BRCA diagnostic slides
$IXTLI_DATA/tcga_brca/features_conch_v15/{slide_id}.h5     CONCH v1.5 features at 20x
$IXTLI_DATA/tcga_brca/features_conch_v15_{10x,5x}/         competitors only (ZoomMIL, HDMIL)
$IXTLI_DATA/tcga_brca/images_1.25x/                        competitors only
$IXTLI_DATA/tcga_rcc/slides/  .../features_conch_v15/      TCGA-KIRC, KIRP and KICH
$IXTLI_DATA/ubc_ocean/labels.csv                           written from the challenge's train.csv
$IXTLI_DATA/ubc_ocean/train_images/  .../train_thumbnails/ the challenge's images
$IXTLI_DATA/ubc_ocean/features_conch_v15/
$IXTLI_DATA/camelyon17/slides/{slide_id}.tif               CAMELYON17 training slides
$IXTLI_DATA/camelyon17/features_conch_v15/
```

`python scripts/check_cohort.py --cohort cohorts/<name>/cohort.yaml` reports what a cohort
file resolves to. To keep data elsewhere, copy a cohort file to `cohorts/local/` (ignored by
git) and change its paths.

## Features

Tiles are 256 x 256 px at 20x without overlap, and features are CONCH v1.5 (768-d),
extracted with TRIDENT (https://github.com/mahmoodlab/TRIDENT). CONCH v1.5 is a gated model on
the Hugging Face Hub (`MahmoodLab/conchv1_5`): request access and log in with
`huggingface-cli login` before the first run.

```bash
TRIDENT=/path/to/TRIDENT scripts/extract_features.sh $IXTLI_DATA/tcga_brca/slides \
    /path/to/trident_job
ln -s /path/to/trident_job/20x_256px_0px_overlap/features_conch_v15 \
    $IXTLI_DATA/tcga_brca/features_conch_v15
```

TRIDENT reads the magnification from the slide's metadata and sizes the level-0 tile so
that every tile covers the tissue of a 256 px tile at 20x. `scripts/slurm/extract_features.sh`
runs the same extraction as a Slurm array, and also extracts Virchow2 and H-optimus-0 features
for the encoder comparison; `scripts/compact_features.py` rewrites the feature files as
contiguous float16 datasets, which read about five times faster.

## TCGA-BRCA, estrogen receptor status

- Slides: the diagnostic (DX) H&E slides of TCGA-BRCA from the GDC data portal
  (https://portal.gdc.cancer.gov, open access), one `{slide_id}.svs` per slide, the slide id
  being the file name without extension. `scripts/download_tcga.py` writes the manifest of the
  GDC Data Transfer Tool for the slides of the label table and links the downloaded files
  (1,049 slides, about 1.1 TB):

  ```bash
  python scripts/download_tcga.py manifest cohorts/tcga_brca_er/labels.csv brca_manifest.txt
  gdc-client download -m brca_manifest.txt -d $IXTLI_DATA/tcga_brca/gdc
  python scripts/download_tcga.py link $IXTLI_DATA/tcga_brca/gdc $IXTLI_DATA/tcga_brca/slides
  ```

- Labels: `cohorts/tcga_brca_er/labels.csv`, 1,049 slides of 990 patients; ER- is 0 and
  ER+ is 1, from the ER status by immunohistochemistry of the TCGA clinical data.
- Folds: `cohorts/tcga_brca_er/splits/`, ten folds grouped by patient.
- BCSS (optional, for `scripts/bcss_tissue.py`): the pathologists' regions of 151 TCGA-BRCA
  slides (Amgad et al., Bioinformatics 2019, https://github.com/PathologyDataScience/BCSS),
  `roiBounds.csv` and `masks/`.

## TCGA-RCC, renal cell carcinoma subtype

- Slides: the diagnostic H&E slides of TCGA-KIRC, TCGA-KIRP and TCGA-KICH from the GDC data
  portal, downloaded as for TCGA-BRCA with `cohorts/tcga_rcc/labels.csv` (939 slides, about
  0.9 TB).
- Labels: `cohorts/tcga_rcc/labels.csv`, 939 slides; KIRC is 0, KIRP 1 and KICH 2.
- Folds: `cohorts/tcga_rcc/splits/`, ten folds grouped by case over 938 of them. Two KIRP
  slides are single-level SVS files without a pyramid and are excluded in the cohort file,
  so runs use 936.

## UBC-OCEAN, ovarian carcinoma subtype

- Images: the training images of the UBC-OCEAN challenge on Kaggle
  (https://www.kaggle.com/competitions/UBC-OCEAN; accept the competition's rules, then
  `kaggle competitions download -c UBC-OCEAN`), whole slides and tissue microarrays stored as
  PNG, with the challenge's thumbnails (`train_images/`, `train_thumbnails/`).
- Labels: written from the challenge's `train.csv` to `$IXTLI_DATA/ubc_ocean/labels.csv`
  (the challenge's terms do not allow them here), with `slide_id` and `case_id` the image id
  and `label` the index of the subtype in `[HGSC, LGSC, EC, CC, MC]`:

  ```python
  import pandas as pd
  t = pd.read_csv('train.csv')
  classes = ['HGSC', 'LGSC', 'EC', 'CC', 'MC']
  pd.DataFrame({'slide_id': t.image_id, 'label': t.label.map(classes.index),
                'case_id': t.image_id}).to_csv('labels.csv', index=False)
  ```

- Folds: `cohorts/ubc_ocean/splits/`, ten folds of the 497 images with tile coordinates, in
  which every image is in the test partition once.
- Features: CONCH v1.5 (768-d) on the 256 px tiles of each image's level 0, one HDF5 file
  per image with the features and the coordinates (`scripts/encode_tiles.py`,
  `scripts/slurm/encode_tiles.sh`).

## CAMELYON17, lymph-node metastasis

- Slides: the 500 training slides of the CAMELYON17 challenge (sentinel lymph nodes of
  breast cancer, 100 patients with five nodes each, 20 patients from each of five centers),
  the slides with public labels. The data set, its `stages.csv` and its annotations are
  under CC0 on the Registry of Open Data on AWS:

  ```bash
  aws s3 sync --no-sign-request s3://camelyon-dataset/CAMELYON17/images/ $IXTLI_DATA/camelyon17/slides/
  aws s3 sync --no-sign-request s3://camelyon-dataset/CAMELYON17/annotations/ $IXTLI_DATA/camelyon17/annotations/
  ```

- Labels: `cohorts/camelyon17/labels.csv`, written from `stages.csv`: negative slides are
  0, and slides with isolated tumour cells, micro- or macro-metastases are 1 (318 and 182).
  The columns `stage` and `center` keep each slide's category and center, for analyses by
  lesion size and by center.
- Folds: `cohorts/camelyon17/splits/`, ten folds grouped by patient over the 499 slides
  with features (`scripts/make_splits.py --slide-labels`, since the nodes of one patient can
  differ).
- Annotations: the lesion outlines (`annotations/{slide_id}.xml`) are read by the
  localisation analysis (`ixtli-localisation`, `ixtli_experiments.evaluate.lesion_overlap`).

## Private cohorts of the paper

The paper also reports two private cohorts, an external estrogen-receptor cohort and a
pancreatic adenocarcinoma subtype cohort. Their slides, labels and folds are not distributed,
and the figure and table scripts of this repository draw the public cohorts only.

<br>

<img src="assets/affiliations.png" width="100%" alt="PREMIS lab, Massachusetts General Hospital, Harvard Medical School and the Athinoula A. Martinos Center for Biomedical Imaging">
