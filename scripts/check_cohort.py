"""Check that a cohort file resolves to its inputs before a run starts.

Reads the label table and the split files, then, for a sample of the slides the splits
name, the feature file and its width, the tile coordinates and the slide image. Problems
that stop a run are reported as FAIL and give a non-zero exit status; gaps that only
shrink a run are reported as warn.

Usage::

    python scripts/check_cohort.py --cohort cohorts/tcga_brca_er/cohort.yaml
    python scripts/check_cohort.py --cohort cohorts/tcga_brca_er/cohort.yaml --n 200
"""
import argparse
import os
import random
import sys

import h5py

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from ixtli import config  # noqa: E402
from ixtli.data.cohort import read_labels, read_split, split_file  # noqa: E402

OK, WARN, FAIL = '  ok  ', '  warn', '  FAIL'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--n', type=int, default=50, help='slides sampled for the per-slide checks')
    args = p.parse_args()
    cohort = config.load_cohort(args.cohort)
    fails = []

    def report(status, msg):
        print(f'{status}  {msg}')
        if status is FAIL:
            fails.append(msg)

    labels = read_labels(cohort)
    counts = [sum(v == c for v in labels.values()) for c in range(cohort.n_classes)]
    report(OK, f'labels: {len(labels)} slides, ' +
           ', '.join(f'{n} {c}' for c, n in zip(cohort.classes, counts)))

    ids = set()
    for fold in range(cohort.folds):
        if not os.path.exists(split_file(cohort, fold)):
            report(FAIL, f'missing {split_file(cohort, fold)}')
            continue
        split = read_split(cohort, fold)
        test = set(split['test'])
        if test & set(split['train']) or test & set(split['val']):
            report(FAIL, f'fold {fold}: test slides also in train or val')
        ids |= {s for part in split.values() for s in part}
    if cohort.exclude:
        report(OK, f'{len(ids & cohort.exclude)} split slides excluded by the cohort file')
    unlabelled = ids - set(labels) - cohort.exclude
    report(OK if ids else FAIL, f'splits: {cohort.folds} folds, {len(ids)} slides')
    if unlabelled:
        report(WARN, f'{len(unlabelled)} split slides have no label')

    sample = random.Random(0).sample(sorted(ids & set(labels)), min(args.n, len(ids & set(labels))))
    missing_feat = missing_img = bad = 0
    for sid in sample:
        path = cohort.feature_path(sid)
        if not os.path.exists(path):
            missing_feat += 1
            continue
        with h5py.File(path, 'r') as f:
            if cohort.feature_key not in f:
                bad += 1
                continue
            n, d = f[cohort.feature_key].shape
        if d != cohort.feature_dim:
            report(FAIL, f'{sid}: features are {d}-d, the cohort says {cohort.feature_dim}')
            break
        cpath = cohort.coords_path(sid)
        with h5py.File(cpath, 'r') as f:
            if 'coords' not in f or len(f['coords']) != n:
                bad += 1
        images = [cohort.slide_path(k, sid) for k in ('wsi', 'thumbnail', 'image')]
        if not any(i and os.path.exists(i) for i in images):
            missing_img += 1
    report(OK if not missing_feat else WARN,
           f'features: {len(sample) - missing_feat} of {len(sample)} sampled slides')
    report(OK if not bad else FAIL, f'coordinates: {bad} sampled slides without matching coords')
    report(OK if not missing_img else WARN,
           f'images: {len(sample) - missing_img} of {len(sample)} sampled slides')
    print('\n' + ('FAIL' if fails else 'ready'))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
