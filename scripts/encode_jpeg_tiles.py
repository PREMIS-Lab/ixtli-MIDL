"""Encode the tiles of the JPEG tile files of scripts/tile_jpegs.py with CTransPath.

CTransPath (Wang et al., 2022) is the tile encoder whose features EAGLE's tile selector, CHIEF,
reads (``ixtli_experiments.competitors.eagle``). EAGLE takes these features from STAMP with the original
CTransPath weights (``ctranspath.pth``, SHA-256 7c998680...), the file given to ``--weights``.
The model is built by TRIDENT's CTransPath code, which needs the ``timm_ctp`` package (timm
0.5.4) on the Python path; it runs in float32.

Each slide's file is read whole, its tiles are decoded on the GPU (nvJPEG), scaled to [0, 1]
and normalised with ImageNet's mean and standard deviation, the transforms of STAMP's and
TRIDENT's CTransPath; the tiles of the file are already 224 px. The output is one file per slide
in the layout of the cohort files: ``features`` in float16 and ``coords`` with the attributes of
the tile file, one row per tile in the order of the cohort's feature file.

A file that exists is skipped, and each is written under a temporary name and renamed, so a run
can be resumed. ``--shard i/n`` takes every n-th slide starting at i, for Slurm arrays. The next
slide's file is read while the current one is encoded.

Usage, with the Python of TRIDENT's environment::

    PYTHONPATH=/path/to/timm_ctp-0.5.4 python scripts/encode_jpeg_tiles.py \\
        --trident /path/to/TRIDENT --weights /path/to/ctranspath.pth \\
        --tiles '/data/tcga_brca/tiles_20x_224_jpeg/{slide_id}.h5' \\
        --out /data/tcga_brca/features_ctranspath_20x_fp16 --slides labels.csv --shard 0/10
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiscale_coords import read_slide_ids  # noqa: E402

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SIZE = 224


def read_tiles(path):
    """JPEG bytes of every tile, as uint8 tensors, with the coordinates and their attributes."""
    with h5py.File(path, 'r') as f:
        off = f['offsets'][:]
        blob = f['jpeg'][:]
        coords = f['coords'][:]
        attrs = dict(f['coords'].attrs)
    jpegs = [torch.from_numpy(blob[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
    return jpegs, coords, attrs


def build_ctranspath(trident, weights, device):
    """CTransPath with the given weights and its classification head removed."""
    sys.path.insert(0, trident)
    from trident.patch_encoder_models.model_zoo.ctranspath.ctran import ctranspath

    model = ctranspath(img_size=SIZE)
    model.head = torch.nn.Identity()
    state = torch.load(weights, map_location='cpu', weights_only=True)
    state = {k: v for k, v in state.get('model', state).items() if 'attn_mask' not in k}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any('attn_mask' not in k for k in missing):
        raise SystemExit(f'{weights}: missing {missing}, unexpected {unexpected}')
    return model.to(device).eval()


def encode(model, jpegs, batch, device):
    """CTransPath features of the given JPEG tiles, float16 [N, 768]."""
    from torchvision.io import decode_jpeg

    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode():
        for c in range(0, len(jpegs), batch):
            images = torch.stack(decode_jpeg(jpegs[c:c + batch], device=device))
            if images.shape[-2:] != (SIZE, SIZE):
                raise SystemExit(f'tiles of {tuple(images.shape[-2:])} px, expected {SIZE}')
            x = (images.float() / 255 - mean) / std
            out.append(model(x).cpu().numpy())
    return np.concatenate(out).astype(np.float16)


def write(path, features, coords, attrs):
    tmp = f'{path}.{os.getpid()}.part'
    with h5py.File(tmp, 'w') as f:
        f.create_dataset('features', data=features)
        c = f.create_dataset('coords', data=coords)
        for k, v in attrs.items():
            c.attrs[k] = v
    os.replace(tmp, path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--trident', required=True, help='TRIDENT checkout, imported from there')
    p.add_argument('--weights', required=True, help='CTransPath checkpoint, ctranspath.pth')
    p.add_argument('--tiles', required=True, help='JPEG tile file with {slide_id}')
    p.add_argument('--out', required=True, help='directory of the feature files')
    p.add_argument('--slides', required=True, help='CSV with a slide_id column, or one id per line')
    p.add_argument('--shard', default='0/1', help='i/n: every n-th slide starting at i')
    p.add_argument('--batch', type=int, default=512)
    p.add_argument('--device', default='cuda')
    args = p.parse_args(argv)

    i, n = (int(v) for v in args.shard.split('/'))
    slides = read_slide_ids(args.slides)[i::n]
    os.makedirs(args.out, exist_ok=True)
    todo = []
    for s in slides:
        if os.path.exists(os.path.join(args.out, f'{s}.h5')):
            continue
        if os.path.exists(args.tiles.format(slide_id=s)):
            todo.append(s)
        else:
            print(f'{s}: no tile file {args.tiles.format(slide_id=s)}', flush=True)
    print(f'shard {i}/{n}: {len(slides)} slides, {len(todo)} to encode', flush=True)
    if not todo:
        return
    t = time.time()
    model = build_ctranspath(args.trident, args.weights, args.device)
    print(f'CTransPath loaded in {time.time() - t:.0f} s', flush=True)

    t0, tiles = time.time(), 0
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(read_tiles, args.tiles.format(slide_id=todo[0]))
        for j, s in enumerate(todo):
            jpegs, coords, attrs = nxt.result()
            if j + 1 < len(todo):
                nxt = pool.submit(read_tiles, args.tiles.format(slide_id=todo[j + 1]))
            t = time.time()
            write(os.path.join(args.out, f'{s}.h5'), encode(model, jpegs, args.batch, args.device), coords, attrs)
            tiles += len(jpegs)
            print(f'  {j + 1}/{len(todo)} {s}: {len(jpegs)} tiles in {time.time() - t:.1f} s, '
                  f'{tiles / (time.time() - t0):.0f} tiles/s so far', flush=True)
    print(f'shard {i}/{n}: done, {tiles} tiles in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
