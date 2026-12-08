"""Copy TRIDENT feature files as contiguous datasets, with the features in float16.

TRIDENT writes every dataset of a feature file in chunks of one tile (``chunks=(1, D)``), so
reading a bag walks one chunk per tile: about 0.7 s for a TCGA-BRCA bag of 20,000 CONCH v1.5
tiles on a network file system, most of it in HDF5's chunk index. The copies hold each dataset in one
contiguous block, the features in float16 and everything else unchanged, attributes included;
the same bag reads in about 0.14 s and takes half the space. The feature store casts to float32
on the device, so the model sees the same dtype.

The copies go to a new directory, never over the originals, each written under a temporary
name and renamed; a file already copied is skipped, so the script can be run again after an
interruption. For every file the largest absolute difference between the float32 features and
their float16 copy is recorded, relative to the largest magnitude of the bag.

Usage::

    python scripts/compact_features.py --src .../features_conch_v15 --dst .../features_conch_v15_fp16
    python scripts/compact_features.py --src ... --dst ... --slides slides.txt   # some files only
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import h5py
import numpy as np
from tqdm import tqdm


def compact(src, dst, key='features'):
    """Copy one feature file; return the relative float16 error of its features."""
    tmp = f'{dst}.{os.getpid()}.part'
    err = 0.0
    with h5py.File(src, 'r') as fi, h5py.File(tmp, 'w') as fo:
        fo.attrs.update(dict(fi.attrs))
        for name, ds in fi.items():
            data = ds[:]
            if name == key and data.dtype == np.float32:
                half = data.astype(np.float16)
                scale = float(np.abs(data).max()) or 1.0
                err = float(np.abs(half.astype(np.float32) - data).max()) / scale
                data = half
            out = fo.create_dataset(name, data=data)
            out.attrs.update(dict(ds.attrs))
    os.replace(tmp, dst)
    return err


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True, help='directory of TRIDENT feature files')
    p.add_argument('--dst', required=True, help='directory of the copies')
    p.add_argument('--key', default='features', help='dataset stored in float16')
    p.add_argument('--workers', type=int, default=8, help='processes copying files at once')
    p.add_argument('--slides', default=None,
                   help='text file of slide ids, one per line; only their files are copied')
    args = p.parse_args(argv)

    os.makedirs(args.dst, exist_ok=True)
    names = sorted(f for f in os.listdir(args.src) if f.endswith('.h5'))
    if args.slides:
        with open(args.slides) as fh:
            wanted = {line.strip() + '.h5' for line in fh if line.strip()}
        missing = wanted - set(names)
        if missing:
            raise SystemExit(f'{len(missing)} slides have no file in {args.src}, first {sorted(missing)[0]}')
        names = sorted(wanted)
    todo = [f for f in names if not os.path.exists(os.path.join(args.dst, f))]
    print(f'{len(names)} files, {len(names) - len(todo)} already copied')
    errors, failed = {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(compact, os.path.join(args.src, f), os.path.join(args.dst, f), args.key): f
                for f in todo}
        for fu in tqdm(as_completed(futs), total=len(futs), desc='files'):
            try:
                errors[futs[fu]] = fu.result()
            except Exception as e:
                failed.append(futs[fu])
                print(f'  {futs[fu]} failed: {e}')
    if errors:
        worst = max(errors, key=errors.get)
        print(f'largest float16 error: {errors[worst]:.2e} of the largest magnitude ({worst})')
    print(f'{len(names) - len(failed)} of {len(names)} files in {args.dst}')
    if failed:
        raise SystemExit(f'{len(failed)} files failed')


if __name__ == '__main__':
    main()
