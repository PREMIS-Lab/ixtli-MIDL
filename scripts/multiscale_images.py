"""The inputs of the competitor methods from plain images (PNG), each image decoded once.

scripts/multiscale_coords.py, scripts/encode_wsi_tiles.py and scripts/tile_jpegs.py read the
tiles of a slide through OpenSlide, which does not open plain images such as the PNG files of
UBC-OCEAN. This script reads each image whole with PIL, as scripts/encode_tiles.py does, and
writes from it what those scripts write for a slide. The 20x tiles are those of the cohort's
feature file (``--source``): level 0 of the image is at 20x (``patch_size_level0`` of the
coordinates, the tile side). The outputs go to the cohort data directory ``--out``:

    OUT/features_<encoder>_10x_fp16/{slide_id}.h5   with --encoder: the 10x and 5x cells over
    OUT/features_<encoder>_5x_fp16/{slide_id}.h5    the 20x tiles (ixtli_experiments.data.multiscale), each
                                                    cut from the image (2 x 2 and 4 x 4 tiles)
                                                    and resized to the tile side (bicubic, as
                                                    TRIDENT's patcher resizes), then encoded
    OUT/images_1.25x/{slide_id}.h5                  with --lowres: every 20x tile reduced to
                                                    16 x 16 px by averaging (box filter)
    OUT/tiles_20x_224_jpeg/{slide_id}.h5            with --jpeg: every 20x tile resized to
                                                    224 px (bicubic), JPEG at quality 90

in the layouts of those scripts: ``features`` and ``coords``; ``images`` and ``coords``;
``jpeg``, ``offsets`` and ``coords``. Every dataset is stored contiguously. The coordinates of
the 10x and 5x files carry the attributes of the 20x tiles with the ``patch_size_level0`` and
``target_magnification`` of their grid; the other files carry the 20x coordinates. A region
that extends past the image is filled with black, as OpenSlide fills it.

A file that exists is skipped, and each is written under a temporary name and renamed, so a run
can be resumed; an image whose files all exist is not read. ``--shard i/n`` takes every n-th
image starting at i, for Slurm arrays.

Usage, with the Python of TRIDENT's environment for ``--encoder``::

    python scripts/multiscale_images.py --source '/data/ubc_ocean/features_conch_v15_fp16/{slide_id}.h5' \\
        --images '/data/UBC-OCEAN/images/train_images/{slide_id}.png' --slides slides.txt \\
        --out /data/ubc_ocean --lowres --jpeg
    python scripts/multiscale_images.py --source ... --images ... --slides slides.txt \\
        --out /data/ubc_ocean --encoder conch_v15 --trident /path/to/TRIDENT
"""
import argparse
import io
import os
import sys
import time

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from multiscale_coords import COORD_ATTRS, grid_attrs, read_slide_ids, read_tiles, write_h5  # noqa: E402

from ixtli_experiments.data.multiscale import coarser_grid  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
GRIDS = (('10x', 2), ('5x', 4))
LOWRES, JPEG_SIZE, JPEG_QUALITY = 16, 224, 90


class Regions:
    """Square regions of an image, resized to ``side`` and transformed; a torch dataset."""

    def __init__(self, image, coords, size0, side, transform):
        self.image, self.coords, self.size0, self.side, self.transform = image, coords, size0, side, transform

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, i):
        x, y = (int(v) for v in self.coords[i])
        im = self.image.crop((x, y, x + self.size0, y + self.size0))
        if self.size0 != self.side:
            im = im.resize((self.side, self.side), Image.Resampling.BICUBIC)
        return self.transform(im)


def encode(encoder, image, cells, size0, side, args):
    """Features of the cells of one image, as float16."""
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(Regions(image, cells, size0, side, encoder.eval_transforms), batch_size=args.batch,
                        num_workers=args.workers, shuffle=False)
    out = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=encoder.precision,
                                                enabled=encoder.precision != torch.float32):
        for batch in loader:
            out.append(encoder(batch.to(args.device)).float().cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def lowres(image, coords, size0):
    """Every tile reduced to ``LOWRES x LOWRES`` px by averaging, uint8 [N, LOWRES, LOWRES, 3]."""
    out = np.empty((len(coords), LOWRES, LOWRES, 3), dtype=np.uint8)
    for i, (x, y) in enumerate(coords):
        im = image.crop((int(x), int(y), int(x) + size0, int(y) + size0))
        out[i] = np.asarray(im.resize((LOWRES, LOWRES), Image.Resampling.BOX))
    return out


def jpegs(image, coords, size0):
    """JPEG bytes of every tile, resized to ``JPEG_SIZE`` px, concatenated, and their offsets."""
    parts, offsets = [], [0]
    for x, y in coords:
        im = image.crop((int(x), int(y), int(x) + size0, int(y) + size0))
        if size0 != JPEG_SIZE:
            im = im.resize((JPEG_SIZE, JPEG_SIZE), Image.Resampling.BICUBIC)
        buf = io.BytesIO()
        im.save(buf, 'JPEG', quality=JPEG_QUALITY)
        parts.append(buf.getvalue())
        offsets.append(offsets[-1] + len(parts[-1]))
    return np.frombuffer(b''.join(parts), dtype=np.uint8), np.array(offsets, dtype=np.int64)


def outputs(args, slide_id):
    """Paths of the files this run writes for one image, by kind."""
    paths = {}
    if args.encoder:
        for mag, _ in GRIDS:
            paths[mag] = os.path.join(args.out, f'features_{args.encoder}_{mag}_fp16', f'{slide_id}.h5')
    if args.lowres:
        paths['lowres'] = os.path.join(args.out, 'images_1.25x', f'{slide_id}.h5')
    if args.jpeg:
        paths['jpeg'] = os.path.join(args.out, f'tiles_20x_{JPEG_SIZE}_jpeg', f'{slide_id}.h5')
    return paths


def write_image(slide_id, encoder, args):
    """Write the missing files of one image; a line for the log."""
    todo = {k: p for k, p in outputs(args, slide_id).items() if not os.path.exists(p)}
    src, img = args.source.format(slide_id=slide_id), args.images.format(slide_id=slide_id)
    if not todo:
        return f'{slide_id}: all files exist'
    if not os.path.exists(src) or not os.path.exists(img):
        return f'{slide_id}: no {"tile" if not os.path.exists(src) else "image"} file, left out'
    t = time.time()
    coords, attrs = read_tiles(src)
    size0 = int(attrs['patch_size_level0'])
    keep = {k: attrs[k] for k in COORD_ATTRS + ('level_dim',) if k in attrs}
    image = Image.open(img)
    image = image.convert('RGB') if image.mode != 'RGB' else image
    image.load()
    done = [f'{len(coords)} tiles, image read in {time.time() - t:.0f} s']
    for mag, factor in GRIDS:
        if mag in todo:
            cells, _ = coarser_grid(coords, size0, factor)
            feats = encode(encoder, image, cells, size0 * factor, int(attrs['patch_size']), args)
            cattrs = grid_attrs(keep, factor)
            cattrs['level_dim'] = keep['level_dim']
            write_h5(todo[mag], {'features': feats, 'coords': cells}, {'coords': cattrs})
            done.append(f'{mag} {len(cells)}')
    if 'lowres' in todo:
        low = dict(keep, patch_size=LOWRES, target_magnification=1.25)
        write_h5(todo['lowres'], {'images': lowres(image, coords, size0), 'coords': coords}, {'coords': low})
        done.append('1.25x')
    if 'jpeg' in todo:
        jpeg, offsets = jpegs(image, coords, size0)
        write_h5(todo['jpeg'], {'jpeg': jpeg, 'offsets': offsets, 'coords': coords},
                 {'coords': dict(keep, size=JPEG_SIZE, quality=JPEG_QUALITY)})
        done.append(f'JPEG {jpeg.nbytes / 1e6:.0f} MB')
    return f'{slide_id}: ' + ', '.join(done) + f', {time.time() - t:.0f} s'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--source', required=True, help='20x feature or coordinates file with {slide_id}')
    p.add_argument('--images', required=True, help='image path with {slide_id}')
    p.add_argument('--slides', required=True, help='CSV with a slide_id column, or one id per line')
    p.add_argument('--out', required=True, help='cohort data directory')
    p.add_argument('--encoder', default=None, help='TRIDENT patch encoder of the 10x and 5x cells')
    p.add_argument('--trident', default=None, help='TRIDENT checkout, imported from there')
    p.add_argument('--lowres', action='store_true', help='write the 1.25x view of every tile')
    p.add_argument('--jpeg', action='store_true', help='write every tile as JPEG')
    p.add_argument('--shard', default='0/1', help='i/n: every n-th image starting at i')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--workers', type=int, default=1, help='processes cutting and transforming cells')
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)
    if not (args.encoder or args.lowres or args.jpeg):
        p.error('nothing to write: give --encoder, --lowres or --jpeg')
    if args.encoder and not args.trident:
        p.error('--encoder needs --trident')

    i, n = (int(v) for v in args.shard.split('/'))
    slides = read_slide_ids(args.slides)[i::n]
    pending = [s for s in slides if not all(os.path.exists(q) for q in outputs(args, s).values())]
    print(f'shard {i}/{n}: {len(slides)} images, {len(slides) - len(pending)} written, '
          f'{len(pending)} to write', flush=True)
    encoder = None
    if pending and args.encoder:
        sys.path.insert(0, args.trident)
        from trident.patch_encoder_models.load import encoder_factory

        encoder = encoder_factory(args.encoder).to(args.device).eval()
    for s in pending:
        print(write_image(s, encoder, args), flush=True)
    for kind in outputs(args, 'x'):
        done = sum(os.path.exists(outputs(args, s)[kind]) for s in slides)
        print(f'this shard, {kind}: {len(slides)} images, {done} written', flush=True)


if __name__ == '__main__':
    main()
