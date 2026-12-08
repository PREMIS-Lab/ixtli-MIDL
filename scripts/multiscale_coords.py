"""Tile grids at 10x and 5x aligned with the 20x tiles of a cohort, and 1.25x views of the tiles.

The 20x tiles of a cohort lie on a grid anchored at the level-0 origin with a step of one tile
(TRIDENT tiles a slide from (0, 0) without overlap, so every coordinate is a multiple of the
tile's level-0 size). A grid ``f`` times coarser has cells of ``f x f`` tiles with the same
origin: a 10x tile of 256 px covers exactly 2 x 2 tiles of 256 px at 20x, a 5x tile 4 x 4.
A cell is kept when it contains at least one 20x tile, so the coarser grids cover the same
tissue as the 20x tiles and nothing else.

For each slide the script writes one coordinates file per magnification,

    OUT/coords_10x/{slide_id}.h5
    OUT/coords_5x/{slide_id}.h5

with a ``coords`` dataset (int64, level-0 ``(x, y)`` of the cells' top-left corners, sorted by
x and then y, as TRIDENT orders its tiles) and TRIDENT's coordinate attributes: ``patch_size``
(256, the tile side at the target magnification), ``patch_size_level0``,
``level0_magnification``, ``target_magnification``, ``overlap`` and ``name``. These are the
coordinates that scripts/encode_wsi_tiles.py encodes.

With ``--wsi``, it also writes the 1.25x view of every 20x tile, the low-resolution input of
HDMIL's pre-screening network,

    OUT/images_1.25x/{slide_id}.h5

with ``images`` (uint8, N x 16 x 16 x 3, one image per 20x tile and in the order of the 20x
file) and ``coords`` (the 20x coordinates, with ``target_magnification`` 1.25 and
``patch_size`` 16). Each image is read from the pyramid level closest to 1.25x without going
below it and reduced to 16 x 16 px by averaging.

The grids and the tables of children are computed by ``ixtli_experiments.data.multiscale``, which the
competitor models read at load time.

Every file is written under a temporary name and renamed, and a file that exists is skipped,
so the script can be run again after an interruption. ``--shard i/n`` takes every n-th slide
starting at i, for Slurm arrays.

``--check`` reads instead the files written for each slide, and the feature files given with
``--features``, and verifies that they are aligned with the 20x tiles: every coarser cell is on
its grid and holds at least one 20x tile, every 20x tile has its cell, features and
coordinates have the same rows, features are float16 and stored contiguously, and, when the
1.25x directory exists, there is one image per 20x tile with the 20x coordinates.

Usage::

    python scripts/multiscale_coords.py --source '.../features_conch_v15_fp16/{slide_id}.h5' \\
        --slides cohorts/camelyon17/labels.csv --out /data/camelyon17 \\
        [--wsi '/data/CAMELYON17/WSI/{slide_id}.tif']
    python scripts/multiscale_coords.py --source ... --slides ... --out /data/camelyon17 --check \\
        --features '/data/camelyon17/features_conch_v15_{mag}_fp16/{slide_id}.h5'
"""
import argparse
import csv
import os
import sys
import time

import h5py
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from ixtli_experiments.data.multiscale import child_table, coarser_grid  # noqa: E402

SOURCE_MAG = 20
COORD_ATTRS = ('patch_size', 'patch_size_level0', 'level0_magnification', 'target_magnification',
               'overlap', 'name')


def mag_name(mag):
    """Directory suffix of a magnification: 10 -> '10x', 1.25 -> '1.25x'."""
    return f'{mag:g}x'


def read_slide_ids(path):
    """Slide ids of a CSV with a ``slide_id`` column, or of a text file with one id per line."""
    with open(path) as fh:
        first = fh.readline()
        fh.seek(0)
        if 'slide_id' in first.strip().split(','):
            return sorted({r['slide_id'].strip() for r in csv.DictReader(fh) if r['slide_id'].strip()})
        return sorted({line.strip() for line in fh if line.strip()})


def read_tiles(path):
    """Coordinates of the tiles in a feature or coordinates file and their attributes.

    Returns
    -------
    coords : ndarray of int64, shape (N, 2)
    attrs : dict
        Attributes of the ``coords`` dataset.
    """
    with h5py.File(path, 'r') as f:
        ds = f['coords']
        return np.asarray(ds[:], dtype=np.int64), dict(ds.attrs)


def grid_attrs(attrs, factor):
    """Coordinate attributes of a grid ``factor`` times coarser than the one of ``attrs``.

    The tile keeps its side in pixels at its own magnification (``patch_size``); its level-0
    side and the target magnification change by ``factor``.
    """
    out = {k: attrs[k] for k in COORD_ATTRS if k in attrs}
    out['patch_size_level0'] = int(attrs['patch_size_level0']) * int(factor)
    mag = float(attrs['target_magnification']) / factor
    out['target_magnification'] = int(mag) if mag == int(mag) else mag
    return out


def write_h5(path, datasets, attrs):
    """Write datasets stored contiguously, with attributes per dataset, under a temporary name."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.{os.getpid()}.part'
    with h5py.File(tmp, 'w') as f:
        for name, data in datasets.items():
            f.create_dataset(name, data=data).attrs.update(attrs.get(name, {}))
    os.replace(tmp, path)


def lowres_images(slide, coords, size0, level0_mag, mag=1.25, size=16):
    """Low-magnification view of each tile, read from the slide's pyramid.

    Parameters
    ----------
    slide : openslide.OpenSlide
    coords : ndarray of int, shape (N, 2)
        Level-0 top-left corners of the tiles.
    size0 : int
        Level-0 side of a tile.
    level0_mag : float
        Magnification of level 0.
    mag : float
        Magnification of the view.
    size : int
        Side of each image; ``size0 * mag / level0_mag`` for an undistorted view.

    Returns
    -------
    ndarray of uint8, shape (N, size, size, 3)
        Each tile's region read at the pyramid level with the largest downsample not above
        ``level0_mag / mag`` and reduced to ``size x size`` by averaging (box filter).
    """
    from PIL import Image

    ds = level0_mag / mag
    level = max(i for i, d in enumerate(slide.level_downsamples) if d <= ds * 1.01)
    side = int(round(size0 / slide.level_downsamples[level]))
    out = np.empty((len(coords), size, size, 3), dtype=np.uint8)
    for i, (x, y) in enumerate(coords):
        im = slide.read_region((int(x), int(y)), level, (side, side)).convert('RGB')
        if side != size:
            im = im.resize((size, size), Image.Resampling.BOX)
        out[i] = np.asarray(im)
    return out


def write_slide(slide_id, args, mags):
    """Write the missing coordinates and 1.25x files of one slide; return what was written."""
    src = args.source.format(slide_id=slide_id)
    if not os.path.exists(src):
        return 'no 20x tiles'
    coords, attrs = read_tiles(src)
    size0 = int(attrs['patch_size_level0'])
    done = []
    for mag in mags:
        dst = os.path.join(args.out, f'coords_{mag_name(mag)}', f'{slide_id}.h5')
        if os.path.exists(dst):
            continue
        factor = SOURCE_MAG / mag
        cells, _ = coarser_grid(coords, size0, int(factor))
        write_h5(dst, {'coords': cells}, {'coords': grid_attrs(attrs, int(factor))})
        done.append(f'{mag_name(mag)} {len(cells)}')
    if args.wsi:
        dst = os.path.join(args.out, f'images_{mag_name(args.lowres_mag)}', f'{slide_id}.h5')
        wsi = args.wsi.format(slide_id=slide_id)
        if not os.path.exists(dst) and not os.path.exists(wsi):
            done.append(f'no slide file {wsi}')
        elif not os.path.exists(dst):
            from openslide import OpenSlide

            t = time.time()
            slide = OpenSlide(wsi)
            size = int(round(int(attrs['patch_size']) * args.lowres_mag / SOURCE_MAG))
            images = lowres_images(slide, coords, size0, float(attrs['level0_magnification']),
                                   args.lowres_mag, size)
            slide.close()
            low = {k: attrs[k] for k in COORD_ATTRS if k in attrs}
            low.update(patch_size=size, target_magnification=args.lowres_mag)
            write_h5(dst, {'images': images, 'coords': coords}, {'coords': low})
            done.append(f'{mag_name(args.lowres_mag)} images in {time.time() - t:.1f} s')
    return ', '.join(done) or 'all files exist'


def check_slide(slide_id, args, mags):
    """Verify the files of one slide against its 20x tiles; return a list of problems."""
    src = args.source.format(slide_id=slide_id)
    if not os.path.exists(src):
        return ['no 20x tiles']
    coords, attrs = read_tiles(src)
    size0 = int(attrs['patch_size_level0'])
    problems = []
    for mag in mags:
        factor = int(SOURCE_MAG / mag)
        step = size0 * factor
        expected, _ = coarser_grid(coords, size0, factor)
        files = [os.path.join(args.out, f'coords_{mag_name(mag)}', f'{slide_id}.h5')]
        if args.features:
            files.append(args.features.format(mag=mag_name(mag), slide_id=slide_id))
        for path in files:
            if not os.path.exists(path):
                problems.append(f'missing {path}')
                continue
            cells, a = read_tiles(path)
            if int(a['patch_size_level0']) != step or float(a['target_magnification']) != mag:
                problems.append(f'{path}: attributes {a}')
            if (cells % step).any():
                problems.append(f'{path}: cells off the {mag_name(mag)} grid')
            if cells.shape != expected.shape or (cells != expected).any():
                problems.append(f'{path}: cells differ from the 20x tiles')
                continue
            table = child_table(cells, step, coords, size0)
            if (table.max(axis=1) < 0).any():
                problems.append(f'{path}: cells without a 20x tile')
            if (np.bincount(table[table >= 0], minlength=len(coords)) != 1).any():
                problems.append(f'{path}: 20x tiles without exactly one cell')
            if path != files[0]:
                with h5py.File(path, 'r') as f:
                    feats = f['features']
                    if feats.shape[0] != len(cells) or feats.dtype != np.float16 or feats.chunks:
                        problems.append(f'{path}: features {feats.shape} {feats.dtype} chunks {feats.chunks}')
                    elif not np.isfinite(feats[:]).all():
                        problems.append(f'{path}: features not finite')
    images_dir = os.path.join(args.out, f'images_{mag_name(args.lowres_mag)}')
    if args.wsi or os.path.isdir(images_dir):
        path = os.path.join(images_dir, f'{slide_id}.h5')
        if not os.path.exists(path):
            problems.append(f'missing {path}')
        else:
            size = int(round(int(attrs['patch_size']) * args.lowres_mag / SOURCE_MAG))
            with h5py.File(path, 'r') as f:
                img, c = f['images'], f['coords'][:]
                if img.shape != (len(coords), size, size, 3) or img.dtype != np.uint8 or (c != coords).any():
                    problems.append(f'{path}: images {img.shape} {img.dtype}, not the 20x tiles')
    return problems


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, help='20x feature or coordinates file with {slide_id}')
    p.add_argument('--slides', required=True, help='CSV with a slide_id column, or one id per line')
    p.add_argument('--out', required=True, help='cohort data directory')
    p.add_argument('--mags', type=float, nargs='+', default=[10, 5],
                   help='magnifications of the coarser grids, 20 / 2^j')
    p.add_argument('--wsi', default=None, help='slide path with {slide_id}; writes the 1.25x images')
    p.add_argument('--lowres-mag', type=float, default=1.25, help='magnification of the images')
    p.add_argument('--shard', default='0/1', help='i/n: every n-th slide starting at i')
    p.add_argument('--check', action='store_true', help='verify the files instead of writing them')
    p.add_argument('--features', default=None,
                   help='with --check: feature file with {mag} and {slide_id} to verify as well')
    args = p.parse_args(argv)

    for mag in args.mags:
        factor = SOURCE_MAG / mag
        if factor < 2 or factor != int(factor) or int(factor) & (int(factor) - 1):
            raise SystemExit(f'magnification {mag}: 20 / mag must be a power of two above 1')
    i, n = (int(v) for v in args.shard.split('/'))
    slides = read_slide_ids(args.slides)[i::n]
    print(f'shard {i}/{n}: {len(slides)} slides', flush=True)
    bad = 0
    for s in slides:
        if args.check:
            problems = check_slide(s, args, args.mags)
            bad += bool(problems)
            print(f'{s}: ' + ('; '.join(problems) if problems else 'aligned'), flush=True)
        else:
            print(f'{s}: {write_slide(s, args, args.mags)}', flush=True)
    if args.check:
        print(f'{len(slides) - bad} of {len(slides)} slides aligned')
        if bad:
            raise SystemExit(1)


if __name__ == '__main__':
    main()
