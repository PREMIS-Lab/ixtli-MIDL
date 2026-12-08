"""Cross-validation folds grouped by patient and stratified by label.

Reads the cohort's label table (``slide_id``, ``label``, ``case_id``) and keeps the slides
whose feature file exists. The outer split is ``StratifiedGroupKFold`` over cases, so every
slide is tested exactly once and no case appears in two partitions of a fold. Validation
is carved out of the remaining slides with a second grouped, stratified split; which inner
part becomes validation rotates with the fold, so that large cases do not always land in
the same validation set. Both properties are checked before anything is written.

With ``--slide-labels``, the slides of one case may carry different labels (for example the
lymph nodes of one patient); the folds are still grouped by case, and the stratification
follows the slide labels as closely as the grouping allows.

The output is one ``splits_{k}.csv`` per fold in the cohort's ``splits`` directory, with
the columns ``train``, ``val`` and ``test``. Existing splits are never overwritten.

Usage::

    python scripts/make_splits.py --cohort cohorts/tcga_brca_er/cohort.yaml
    python scripts/make_splits.py --cohort cohorts/camelyon17/cohort.yaml --slide-labels
"""
import argparse
import collections
import csv
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from ixtli import config  # noqa: E402
from ixtli.data.cohort import slide_id  # noqa: E402


def load(cohort, slide_labels=False):
    """Labelled slides with a feature file, as arrays of ids, labels and cases.

    Unless ``slide_labels`` is set, every slide of a case must carry the same label, as in
    a task labelled per patient.
    """
    df = pd.read_csv(cohort.labels, dtype={'slide_id': str, 'case_id': str})
    if 'case_id' not in df.columns:
        raise SystemExit(f'{cohort.labels}: a case_id column is needed to group the folds')
    df['slide_id'] = df['slide_id'].map(slide_id)
    have = df['slide_id'].map(lambda s: os.path.exists(cohort.feature_path(s)))
    print(f'{have.sum()} slides with features, {(~have).sum()} without')
    df = df[have]
    conflicting = df.groupby('case_id')['label'].nunique()
    if not slide_labels and (conflicting > 1).any():
        raise SystemExit(f'cases with conflicting labels: {list(conflicting[conflicting > 1].index[:5])}')
    return df['slide_id'].to_numpy(), df['label'].astype(int).to_numpy(), df['case_id'].to_numpy()


def verify(folds, slides, groups):
    """No case spans two partitions of a fold, and every slide is tested exactly once."""
    case_of = dict(zip(slides, groups))
    tested = collections.Counter()
    for i, parts in enumerate(folds):
        cases = [{case_of[s] for s in part} for part in parts]
        for (a, b) in ((0, 1), (0, 2), (1, 2)):
            shared = cases[a] & cases[b]
            if shared:
                raise SystemExit(f'fold {i}: {len(shared)} cases in two partitions')
        tested.update(parts[2])
    if any(n != 1 for n in tested.values()) or set(slides) - set(tested):
        raise SystemExit('some slides are tested more than once or never')
    print(f'verified: no case spans partitions; all {len(slides)} slides tested exactly once')


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--slide-labels', action='store_true',
                   help='labels are per slide and may differ between the slides of a case')
    args = p.parse_args()

    cohort = config.load_cohort(args.cohort)
    if os.path.exists(os.path.join(cohort.splits, 'splits_0.csv')):
        raise SystemExit(f'{cohort.splits} already holds splits; remove them to regenerate')
    slides, y, groups = load(cohort, args.slide_labels)

    outer = StratifiedGroupKFold(n_splits=cohort.folds, shuffle=True, random_state=args.seed)
    folds = []
    for i, (rest, test) in enumerate(outer.split(slides, y, groups)):
        inner = StratifiedGroupKFold(n_splits=cohort.folds - 1, shuffle=True,
                                     random_state=args.seed + i)
        parts = list(inner.split(slides[rest], y[rest], groups[rest]))
        tr, va = parts[i % len(parts)]
        folds.append((slides[rest][tr], slides[rest][va], slides[test]))
    verify(folds, slides, groups)

    os.makedirs(cohort.splits, exist_ok=True)
    label_of = dict(zip(slides, y))
    print(f'\n{"fold":>4}  {"train":>5} {"val":>4} {"test":>4}   test slides per class')
    for i, (tr, va, te) in enumerate(folds):
        n = max(len(tr), len(va), len(te))
        with open(os.path.join(cohort.splits, f'splits_{i}.csv'), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['train', 'val', 'test'])
            for j in range(n):
                w.writerow([part[j] if j < len(part) else '' for part in (tr, va, te)])
        count = collections.Counter(label_of[s] for s in te)
        per_class = '  '.join(f'{name} {count.get(c, 0):>3}' for c, name in enumerate(cohort.classes))
        print(f'{i:>4}  {len(tr):>5} {len(va):>4} {len(te):>4}   {per_class}')
    print(f'\nwrote {cohort.folds} splits to {cohort.splits}')


if __name__ == '__main__':
    main()
