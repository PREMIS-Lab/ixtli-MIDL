"""Write the 20x tiles of a cohort's slides as JPEG images, the input of ADMIL's PriorNet.

For each slide, the tiles of the cohort's feature file (level-0 top-left corners, with the level-0
side ``patch_size_level0`` and the side ``patch_size`` at the target magnification in the
attributes of ``coords``) are read from the slide at the pyramid level with the largest downsample
not above ``patch_size_level0 / patch_size``, as TRIDENT's patcher reads them for the features,
resized to ``--size`` px (bicubic) and encoded as JPEG at ``--quality``. One HDF5 file per slide,
in the order of the feature file:

``jpeg``
    uint8, the bytes of every tile's JPEG concatenated.
``offsets``
    int64 [N + 1]; tile i is ``jpeg[offsets[i]:offsets[i + 1]]``.
``coords``
    The level-0 corners, with the attributes of the feature file and ``size`` and ``quality``.

A file that exists is skipped, and each is written under a temporary name and renamed, so a run
can be resumed. ``--shard i/n`` takes every n-th slide starting at i, for Slurm arrays; the slides
of a shard are read in parallel by ``--workers`` processes, one slide each. Each slide prints its
tile count, its size on disk and its tiles per second.

Usage::

    python scripts/tile_jpegs.py --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --out '/data/tcga_brca/tiles_20x_224_jpeg/{slide_id}.h5' --shard 0/40 --workers 16
"""
import argparse
import io
import os
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from ixtli import config  # noqa: E402
from ixtli.data.cohort import read_labels  # noqa: E402


def tile_jpegs(slide, coords, size0, side_target, size, quality):
    """JPEG bytes of every tile of one slide, concatenated, and the offsets of each tile.

    Parameters
    ----------
    slide : openslide.OpenSlide
    coords : ndarray of int, shape (N, 2)
        Level-0 top-left corners of the tiles.
    size0 : int
        Level-0 side of a tile.
    side_target : int
        Side of a tile at the magnification of the features.
    size, quality : int
        Side of the stored image and its JPEG quality.

    Returns
    -------
    jpeg : ndarray of uint8
    offsets : ndarray of int64, shape (N + 1,)
    """
    from PIL import Image

    ds = size0 / side_target
    level = max(i for i, d in enumerate(slide.level_downsamples) if d <= ds * 1.01)
    side = int(round(size0 / slide.level_downsamples[level]))
    parts, offsets = [], [0]
    for x, y in coords:
        im = slide.read_region((int(x), int(y)), level, (side, side)).convert('RGB')
        if side != size:
            im = im.resize((size, size), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=quality)
        parts.append(buf.getvalue())
        offsets.append(offsets[-1] + len(parts[-1]))
    return np.frombuffer(b''.join(parts), dtype=np.uint8), np.array(offsets, dtype=np.int64)


def write_slide(job):
    """Write the JPEG file of one slide; a line for the log."""
    from ixtli.utils.openslide import openslide

    slide_id, coords_path, wsi_path, out, size, quality = job
    t = time.time()
    with h5py.File(coords_path, 'r') as f:
        coords = np.asarray(f['coords'][:], dtype=np.int64)
        attrs = dict(f['coords'].attrs)
    slide = openslide.OpenSlide(wsi_path)
    try:
        jpeg, offsets = tile_jpegs(slide, coords, int(attrs['patch_size_level0']), int(attrs['patch_size']),
                                   size, quality)
    finally:
        slide.close()
    attrs.update(size=size, quality=quality)
    tmp = f'{out}.{os.getpid()}.part'
    with h5py.File(tmp, 'w') as f:
        f.create_dataset('jpeg', data=jpeg)
        f.create_dataset('offsets', data=offsets)
        f.create_dataset('coords', data=coords).attrs.update(attrs)
    os.replace(tmp, out)
    dt = time.time() - t
    return (f'{slide_id}: {len(coords)} tiles, {jpeg.nbytes / 1e6:.0f} MB, {dt:.0f} s, '
            f'{len(coords) / max(dt, 1e-9):.0f} tiles/s')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='cohort file; its labelled slides are written')
    p.add_argument('--out', required=True, help='output path with {slide_id}')
    p.add_argument('--size', type=int, default=224, help='side of the stored images')
    p.add_argument('--quality', type=int, default=90, help='JPEG quality')
    p.add_argument('--shard', default='0/1', help='i/n: every n-th slide starting at i')
    p.add_argument('--workers', type=int, default=None,
                   help='slides read at once; default one per allocated CPU')
    args = p.parse_args(argv)
    cohort = config.load_cohort(args.cohort)
    if not cohort.wsi:
        raise SystemExit(f'{args.cohort}: the slides block has no wsi')
    i, n = (int(v) for v in args.shard.split('/'))
    slides = sorted(read_labels(cohort))[i::n]
    workers = args.workers or int(os.environ.get('SLURM_CPUS_PER_TASK') or len(os.sched_getaffinity(0)))

    jobs, done = [], 0
    for s in slides:
        out = args.out.format(slide_id=s)
        if os.path.exists(out):
            done += 1
            continue
        src, wsi = cohort.coords_path(s), cohort.slide_path('wsi', s)
        if not os.path.exists(src) or not os.path.exists(wsi):
            print(f'{s}: no {"feature" if not os.path.exists(src) else "slide"} file, left out', flush=True)
            continue
        jobs.append((s, src, wsi, out, args.size, args.quality))
    print(f'shard {i}/{n}: {len(slides)} slides, {done} written, {len(jobs)} to write, {workers} workers',
          flush=True)
    if jobs:
        os.makedirs(os.path.dirname(args.out.format(slide_id='x')), exist_ok=True)
        with Pool(workers) as pool:
            for line in pool.imap_unordered(write_slide, jobs):
                print(line, flush=True)
    written = sum(os.path.exists(args.out.format(slide_id=s)) for s in slides)
    print(f'shard {i}/{n}: {written} of {len(slides)} slides written', flush=True)


if __name__ == '__main__':
    main()
