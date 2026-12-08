"""Encode the tiles of whole-slide images at given coordinates with TRIDENT patch encoders.

For each slide and each magnification, the script reads a coordinates file in TRIDENT's layout
(a ``coords`` dataset of level-0 top-left corners whose attributes hold ``patch_size``,
``level0_magnification`` and ``target_magnification``, as written by
scripts/multiscale_coords.py), and encodes the tiles the way TRIDENT's feature step does: the
slide is opened with TRIDENT's ``OpenSlideWSI``, its patcher reads each tile from the pyramid
level closest to the target magnification without going below it and resizes it to
``patch_size``, and the encoder's own transforms and precision are applied. With several
encoders, each tile is read once and given to every encoder under that encoder's transforms,
so the features of each are those it would give alone. The output is one file per slide and
encoder in the layout of the cohort files: ``features`` in float16 and ``coords`` with the
attributes of the coordinates file plus ``level_dim`` (the slide's level-0 width and height),
both stored contiguously (see compact_features.py).

A file that exists is skipped, and each is written under a temporary name and renamed, so a
run can be resumed. ``--shard i/n`` takes every n-th slide starting at i, for Slurm arrays. A
slide without a coordinates file is reported and left out. Each slide prints its tile count
and its time per magnification, the figures behind the estimates in
scripts/slurm/extract_multiscale.sh.

Usage, with the Python of TRIDENT's environment::

    python scripts/encode_wsi_tiles.py --trident /path/to/TRIDENT --encoder conch_v15 \\
        --wsi '/data/CAMELYON17/WSI/{slide_id}.tif' --mags 10x 5x \\
        --coords '/data/camelyon17/coords_{mag}/{slide_id}.h5' \\
        --out '/data/camelyon17/features_conch_v15_{mag}_fp16' --slides labels.csv
    python scripts/encode_wsi_tiles.py --trident /path/to/TRIDENT --encoder virchow2 hoptimus0 \\
        --wsi '/data/CAMELYON17/WSI/{slide_id}.tif' --mags 20x \\
        --coords '/data/camelyon17/features_conch_v15_fp16/{slide_id}.h5' \\
        --out '/data/camelyon17/features_{encoder}_fp16' --slides labels.csv
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiscale_coords import read_slide_ids  # noqa: E402


def allocated_cpus():
    """CPUs granted to this job: Slurm's count if set, else the process CPU set."""
    return int(os.environ.get('SLURM_CPUS_PER_TASK') or len(os.sched_getaffinity(0)))


class Each:
    """A tile under each of several transforms, as a tuple."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, tile):
        return tuple(t(tile) for t in self.transforms)


def encode(encoders, wsi, coords, attrs, args):
    """Features of the tiles of one slide at the coordinates' magnification, as float16, one
    array per encoder; each tile is read once for all of them."""
    from trident import WSIPatcherDataset

    patcher = wsi.create_patcher(patch_size=int(attrs['patch_size']),
                                 src_mag=float(attrs['level0_magnification']),
                                 dst_mag=float(attrs['target_magnification']),
                                 custom_coords=coords, coords_only=False, pil=True)
    dataset = WSIPatcherDataset(patcher, Each([e.eval_transforms for e in encoders]))
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, shuffle=False,
                        pin_memory=True)
    out = [[] for _ in encoders]
    with torch.inference_mode():
        for imgs, _ in loader:
            for encoder, x, feats in zip(encoders, imgs, out):
                with torch.autocast('cuda', dtype=encoder.precision,
                                    enabled=encoder.precision != torch.float32):
                    feats.append(encoder(x.to(args.device, non_blocking=True)).float().cpu().numpy())
    return [np.concatenate(f).astype(np.float16) for f in out]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trident', required=True, help='TRIDENT checkout, imported from there')
    p.add_argument('--encoder', nargs='+', default=['conch_v15'], help='TRIDENT patch encoders')
    p.add_argument('--wsi', required=True, help='slide path with {slide_id}')
    p.add_argument('--coords', required=True,
                   help='coordinates file with {slide_id}, and {mag} for several magnifications')
    p.add_argument('--out', required=True,
                   help='feature directory, with {mag} for several magnifications and {encoder} for '
                        'several encoders')
    p.add_argument('--mags', nargs='+', default=['10x', '5x'], help='values of {mag}')
    p.add_argument('--slides', required=True, help='CSV with a slide_id column, or one id per line')
    p.add_argument('--shard', default='0/1', help='i/n: every n-th slide starting at i')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--workers', type=int, default=None,
                   help='processes reading tiles; default one per allocated CPU')
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)
    if args.workers is None:
        args.workers = allocated_cpus()
    for key, values in (('encoder', args.encoder), ('mag', args.mags)):
        if len(values) > 1 and '{' + key + '}' not in args.out:
            p.error(f'--out needs {{{key}}} for several values of --{key}')

    sys.path.insert(0, args.trident)
    from trident import OpenSlideWSI
    from trident.patch_encoder_models.load import encoder_factory

    i, n = (int(v) for v in args.shard.split('/'))
    slides = read_slide_ids(args.slides)[i::n]

    def dst(enc, mag, s):
        return os.path.join(args.out.format(mag=mag, encoder=enc), f'{s}.h5')

    pending = [s for s in slides
               if not all(os.path.exists(dst(e, m, s)) for e in args.encoder for m in args.mags)]
    todo = []
    for s in pending:
        if os.path.exists(args.wsi.format(slide_id=s)):
            todo.append(s)
        else:
            print(f'{s}: no slide file {args.wsi.format(slide_id=s)}', flush=True)
    print(f'shard {i}/{n}: {len(slides)} slides, {len(slides) - len(pending)} already encoded, '
          f'{len(todo)} to encode, {args.workers} tile readers', flush=True)
    encoders = {}
    if todo:
        for name in args.encoder:
            t = time.time()
            encoders[name] = encoder_factory(name).to(args.device).eval()
            print(f'{name} loaded in {time.time() - t:.0f} s', flush=True)

    for s in todo:
        wsi = None
        path = args.wsi.format(slide_id=s)
        for mag in args.mags:
            names = [e for e in args.encoder if not os.path.exists(dst(e, mag, s))]
            src = args.coords.format(mag=mag, slide_id=s)
            if not names:
                continue
            if not os.path.exists(src):
                print(f'{s} {mag}: no coordinates file {src}', flush=True)
                continue
            t = time.time()
            with h5py.File(src, 'r') as f:
                coords = np.asarray(f['coords'][:], dtype=np.int64)
                attrs = dict(f['coords'].attrs)
            if wsi is None:
                wsi = OpenSlideWSI(slide_path=path, lazy_init=False)
            feats = encode([encoders[e] for e in names], wsi, coords, attrs, args)
            attrs['level_dim'] = np.array([wsi.width, wsi.height], dtype=np.int64)
            for name, f_enc in zip(names, feats):
                out = dst(name, mag, s)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                tmp = f'{out}.{os.getpid()}.part'
                with h5py.File(tmp, 'w') as f:
                    f.create_dataset('features', data=f_enc)
                    f.create_dataset('coords', data=coords).attrs.update(attrs)
                os.replace(tmp, out)
            dt = time.time() - t
            print(f'{s} {mag}: {len(coords)} tiles in {dt:.1f} s, {len(coords) / dt:.0f} tiles/s, '
                  f'{" ".join(names)}', flush=True)
        if wsi is not None:
            wsi.img.close()
    if torch.cuda.is_available():
        print(f'peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    for name in args.encoder:
        for mag in args.mags:
            done = sum(os.path.exists(dst(name, mag, s)) for s in slides)
            print(f'this shard, {name} {mag}: {len(slides)} slides, {done} with features', flush=True)


if __name__ == '__main__':
    main()
