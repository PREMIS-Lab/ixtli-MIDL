"""Encode the tiles of plain images (PNG, JPEG) with TRIDENT patch encoders.

TRIDENT reads slides through OpenSlide, which does not open plain images such as the PNG
files of UBC-OCEAN. This script reads each image whole with PIL, cuts the tiles at the level-0
coordinates of an existing coordinates file (CLAM's layout: a ``coords`` dataset whose
attributes hold ``patch_size`` and ``level_dim``), encodes them with TRIDENT patch encoders,
each in its precision and with its transforms (an image is read once for all of them), and
writes one file per image and encoder in the layout of the cohort files: ``features`` in
float16, stored contiguously (see compact_features.py), and ``coords`` with the attributes of
the source.

A file that exists is skipped, and each is written under a temporary name and renamed, so a
run can be resumed. ``--shard i/n`` takes every n-th image starting at i, for Slurm arrays.

Usage, with the Python of TRIDENT's environment::

    python scripts/encode_tiles.py --trident /path/to/TRIDENT --encoder conch_v15 \\
        --images '/data/UBC-OCEAN/images/train_images/{slide_id}.png' \\
        --coords '/data/UBC-OCEAN/tiles/patches/{slide_id}.h5' \\
        --slides slides.txt --out /data/ubc_ocean/features_conch_v15_fp16
    python scripts/encode_tiles.py --trident /path/to/TRIDENT --encoder virchow2 hoptimus0 \\
        --images '/data/UBC-OCEAN/images/train_images/{slide_id}.png' \\
        --coords '/data/UBC-OCEAN/tiles/patches/{slide_id}.h5' \\
        --slides slides.txt --out '/data/ubc_ocean/features_{encoder}_fp16'
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encode_wsi_tiles import Each  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


class Tiles(Dataset):
    """The tiles of one image at the given level-0 coordinates, transformed."""

    def __init__(self, image, coords, size, transform):
        self.image, self.coords, self.size, self.transform = image, coords, size, transform

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        x, y = (int(v) for v in self.coords[i])
        return self.transform(self.image.crop((x, y, x + self.size, y + self.size)))


def encode(encoders, image, coords, size, args):
    """Features of the tiles of one image as float16, one array per encoder."""
    loader = DataLoader(Tiles(image, coords, size, Each([e.eval_transforms for e in encoders])),
                        batch_size=args.batch, num_workers=args.workers, shuffle=False)
    out = [[] for _ in encoders]
    with torch.inference_mode():
        for batch in loader:
            for encoder, x, feats in zip(encoders, batch, out):
                with torch.autocast('cuda', dtype=encoder.precision,
                                    enabled=encoder.precision != torch.float32):
                    feats.append(encoder(x.to(args.device)).float().cpu().numpy())
    return [np.concatenate(f).astype(np.float16) for f in out]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trident', required=True, help='TRIDENT checkout, imported from there')
    p.add_argument('--encoder', nargs='+', default=['conch_v15'], help='TRIDENT patch encoders')
    p.add_argument('--images', required=True, help='image path with {slide_id}')
    p.add_argument('--coords', required=True, help='coordinates file with {slide_id}')
    p.add_argument('--slides', required=True, help='text file of slide ids, one per line')
    p.add_argument('--out', required=True,
                   help='directory of the feature files, with {encoder} for several encoders')
    p.add_argument('--shard', default='0/1', help='i/n: every n-th slide starting at i')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--workers', type=int, default=1, help='processes cutting and transforming tiles')
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)
    if len(args.encoder) > 1 and '{encoder}' not in args.out:
        p.error('--out needs {encoder} for several encoders')

    sys.path.insert(0, args.trident)
    from trident.patch_encoder_models.load import encoder_factory

    i, n = (int(v) for v in args.shard.split('/'))
    with open(args.slides) as fh:
        slides = sorted(line.strip() for line in fh if line.strip())[i::n]
    def dst(enc, s):
        return os.path.join(args.out.format(encoder=enc), f'{s}.h5')

    todo = [s for s in slides if not all(os.path.exists(dst(e, s)) for e in args.encoder)]
    print(f'shard {i}/{n}: {len(slides)} slides, {len(slides) - len(todo)} already encoded', flush=True)
    if not todo:
        return
    encoders = {}
    for name in args.encoder:
        os.makedirs(args.out.format(encoder=name), exist_ok=True)
        encoders[name] = encoder_factory(name).to(args.device).eval()

    for s in todo:
        names = [e for e in args.encoder if not os.path.exists(dst(e, s))]
        t = time.time()
        with h5py.File(args.coords.format(slide_id=s), 'r') as f:
            coords = f['coords'][:]
            attrs = dict(f['coords'].attrs)
        size = int(attrs['patch_size'])
        image = Image.open(args.images.format(slide_id=s))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        loaded = time.time() - t
        feats = encode([encoders[e] for e in names], image, coords, size, args)
        del image
        for name, f_enc in zip(names, feats):
            out = dst(name, s)
            tmp = f'{out}.{os.getpid()}.part'
            with h5py.File(tmp, 'w') as f:
                f.create_dataset('features', data=f_enc)
                f.create_dataset('coords', data=coords).attrs.update(attrs)
            os.replace(tmp, out)
        print(f'{s}: {len(coords)} tiles, image read in {loaded:.0f} s, done in {time.time() - t:.0f} s, '
              f'{" ".join(names)}', flush=True)
    for name in args.encoder:
        done = sum(os.path.exists(dst(name, s)) for s in slides)
        print(f'this shard, {name}: {len(slides)} slides, {done} with features', flush=True)


if __name__ == '__main__':
    main()
