"""Wall-clock time of the preprocessing every method shares: the tissue segmentation and the
tiling of one slide with TRIDENT, as the feature extraction of the project runs them.

Each slide goes through the two steps of ``scripts/extract_features.sh`` that precede the
encoder, one slide at a time and with the settings of the paper: tissue segmentation with the
HEST segmenter (DeepLabV3 on 512 px patches of the 10x view, float16 on the GPU, the mask
turned into contours) and tiling (the 20x grid of 256 px tiles without overlap, kept where it
meets the contours). Both run through TRIDENT's ``OpenSlideWSI`` methods, ``segment_tissue``
and ``extract_tissue_coords``, with one tile reader per CPU the process was given, as
``scripts/slurm/run_trident.py`` sizes them. The stages are

``open``          opening the slide and reading its metadata
``thumbnail``     reading the 1000 px thumbnail the segmenter saves and draws its contours on
``segmentation``  the rest of ``segment_tissue``: reading the 10x patches, the segmenter, the
                  mask to contours, and the GeoJSON, thumbnail and overlay files
``tiling``        ``extract_tissue_coords``: the 20x grid against the contours, written as
                  TRIDENT's coordinate file

and ``total`` is the wall-clock of the whole preprocessing. Every stage on the GPU is
synchronised before its clock stops. Before each slide the slide file is dropped from the page
cache (``posix_fadvise``), so every slide is read cold from the file server. The tiles found
are counted (``n_tiles``) next to the tiles of the slide's feature file (``n_tiles_features``),
which these same steps produced when the cohort was extracted. On the CPU the segmenter runs
in float32.

The slides are the ones ``scripts/cost_time.py`` timed: the test slides of fold 0 in the order
of a permutation with seed 32, the first as a warm-up that is not recorded; when
``cost/time_<cohort>.csv`` exists under the output root, the ids are checked against it. One row
per slide and device is appended to ``--out`` as soon as it is measured; slides already there
are skipped, so a run can be resumed. TRIDENT's files go to a temporary directory under
``--tmp``, deleted at the end.

Usage, with the Python of TRIDENT's environment, the package on the path and one GPU::

    CUDA_VISIBLE_DEVICES=1 taskset -c 44-46 python scripts/cost_segmentation.py \\
        --cohort cohorts/tcga_brca_er/cohort.yaml --slides 30 \\
        --out $IXTLI_OUTPUT/cost/segmentation_tcga_brca_er.csv
"""
import argparse
import contextlib
import os
import shutil
import sys
import tempfile
import time

import h5py
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ixtli import config  # noqa: E402
from ixtli.data.cohort import fold_slides, read_labels  # noqa: E402

STAGES = ('open', 'thumbnail', 'segmentation', 'tiling')
SEGMENTER, SEG_THRESHOLD, SEG_BATCH = 'hest', 0.5, 16     # run_batch_of_slides.py defaults
MAG, PATCH, OVERLAP = 20, 256, 0                          # extract_features.sh


def drop_cache(path):
    """Evict a file from the page cache, so the next read comes from the file server."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class Clock:
    """Seconds per stage; the GPU is synchronised at both ends of a stage."""

    def __init__(self, device):
        self.cuda = device.startswith('cuda')
        self.t = dict.fromkeys(STAGES, 0.0)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    @contextlib.contextmanager
    def stage(self, name):
        self.sync()
        t0 = time.perf_counter()
        yield
        self.sync()
        self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0


def count_tiles(path):
    with h5py.File(path, 'r') as f:
        return int(f['coords'].shape[0])


def build_segmenter(device):
    from trident.segmentation_models.load import segmentation_model_factory
    model = segmentation_model_factory(SEGMENTER, confidence_thresh=SEG_THRESHOLD, device=device)
    if not device.startswith('cuda'):
        model.precision = torch.float32
    return model


def preprocess(path, segmenter, job_dir, workers, clock):
    """Segment and tile one slide as TRIDENT's segmentation and coords tasks do.

    Returns the ``OpenSlideWSI`` and the path of the coordinate file it wrote.
    """
    from trident import OpenSlideWSI
    with clock.stage('open'):
        wsi = OpenSlideWSI(slide_path=path, lazy_init=False, max_workers=workers)
    # segment_tissue reads the thumbnail itself; its read is timed through the method it calls.
    read_thumbnail = wsi.get_thumbnail

    def timed_thumbnail(size):
        with clock.stage('thumbnail'):
            return read_thumbnail(size)

    wsi.get_thumbnail = timed_thumbnail
    with clock.stage('segmentation'):
        wsi.segment_tissue(segmentation_model=segmenter, target_mag=segmenter.target_mag,
                           holes_are_tissue=True, job_dir=job_dir, batch_size=SEG_BATCH)
    clock.t['segmentation'] -= clock.t['thumbnail']       # the thumbnail stage ran inside it
    with clock.stage('tiling'):
        coords = wsi.extract_tissue_coords(target_mag=MAG, patch_size=PATCH,
                                           save_coords=os.path.join(job_dir, f'{MAG}x_{PATCH}px_{OVERLAP}px_overlap'),
                                           overlap=OVERLAP, min_tissue_proportion=0.0)
    return wsi, coords


def timed_slides(cohort, fold, n, root):
    """Warm-up slide and the ``n`` slides timed, in the order of scripts/cost_time.py."""
    slides = fold_slides(cohort, fold, ['test'], read_labels(cohort))
    order = np.random.default_rng(32).permutation(len(slides))
    warm, chosen = slides[order[0]], [slides[i] for i in order[1:1 + n]]
    reference = os.path.join(root, 'cost', f'time_{cohort.name}.csv')
    if os.path.exists(reference):
        ids = list(dict.fromkeys(pd.read_csv(reference).slide_id))
        if [s.slide_id for s in chosen] != ids[:n]:
            raise SystemExit(f'{reference}: its slides differ from the test slides of fold {fold} drawn here')
    return warm, chosen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='cohort file with the slides block')
    p.add_argument('--out', required=True, help='CSV the rows are appended to')
    p.add_argument('--fold', type=int, default=0, help='fold whose test slides are timed')
    p.add_argument('--slides', type=int, default=30, help='test slides drawn at random (seed 32)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=None,
                   help='tile reading processes; default one per CPU of the process affinity set')
    p.add_argument('--tmp', default=None, help="directory for TRIDENT's temporary job directory")
    p.add_argument('--output-root', default=None)
    args = p.parse_args(argv)
    cpus = len(os.sched_getaffinity(0))
    workers = args.workers if args.workers is not None else cpus
    torch.set_num_threads(cpus)
    cohort = config.load_cohort(args.cohort)
    root = config.output_root(args.output_root)
    gpu = torch.cuda.get_device_name(0) if args.device.startswith('cuda') else 'cpu'
    segmenter = build_segmenter(args.device)
    warm, chosen = timed_slides(cohort, args.fold, args.slides, root)
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev.slide_id, prev.device))
    print(f'{cohort.name}: {len(chosen)} test slides of fold {args.fold}, device {args.device} ({gpu}), '
          f'{workers} readers, {cpus} threads', flush=True)
    if args.tmp:
        os.makedirs(args.tmp, exist_ok=True)
    job_dir = tempfile.mkdtemp(prefix='trident_', dir=args.tmp)
    try:
        wsi, _ = preprocess(cohort.slide_path('wsi', warm.slide_id), segmenter, job_dir, workers, Clock(args.device))
        wsi.img.close()                                        # warm-up, not recorded
        for slide in chosen:
            if (slide.slide_id, args.device) in done:
                continue
            path = cohort.slide_path('wsi', slide.slide_id)
            drop_cache(path)
            clock = Clock(args.device)
            t0 = time.perf_counter()
            wsi, coords = preprocess(path, segmenter, job_dir, workers, clock)
            clock.sync()
            total = time.perf_counter() - t0
            row = {'cohort': cohort.name, 'slide_id': slide.slide_id, 'device': args.device, 'gpu': gpu,
                   'readers': workers, 'n_tiles': count_tiles(coords), 'n_tiles_features': count_tiles(slide.features),
                   'width': wsi.width, 'height': wsi.height, 'mpp': wsi.mpp, 'mag': wsi.mag,
                   **{f'{k}_s': round(v, 3) for k, v in clock.t.items()}, 'total_s': round(total, 3)}
            wsi.img.close()
            pd.DataFrame([row]).to_csv(args.out, mode='a', header=not os.path.exists(args.out), index=False)
            print(f"{slide.slide_id[:24]:24s} {row['n_tiles']:6d} tiles ({row['n_tiles_features']:6d} in features) "
                  f"{total:8.1f} s  " + '  '.join(f'{k} {v:.1f}' for k, v in clock.t.items()), flush=True)
    finally:
        shutil.rmtree(job_dir, ignore_errors=True)
    rows = pd.read_csv(args.out)
    rows = rows[(rows.cohort == cohort.name) & (rows.device == args.device)]
    print(f'{cohort.name} {args.device}: medians over {len(rows)} slides  '
          + '  '.join(f'{c[:-2]} {rows[c].median():.1f} s' for c in [f'{s}_s' for s in STAGES] + ['total_s']))


if __name__ == '__main__':
    main()
