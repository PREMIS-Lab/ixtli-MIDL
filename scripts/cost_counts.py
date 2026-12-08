"""Tiles read and encoder passes per slide for every method, on the test slides of every fold.

The count that makes the methods comparable: how many tiles each one reads from the slide and
passes through the tile encoder, at each magnification, to classify one slide. The full bag
encodes the N tiles of the slide at 20x; ixtli reads the thumbnail and encodes k tiles at 20x;
random, grid and haematoxylin selections encode k (the last also reads the thumbnail); the
attention oracle encodes the N tiles to choose k; ZoomMIL encodes every 5x cell and 4k tiles at
10x and at 20x (the counts its evaluation saved per slide); HDMIL reads the 1.25x view of every
tile position for its low-resolution network and encodes the tiles it keeps at 20x; each LRMIL
proxy encodes every cell of its student's magnification, the 5x grid and the 10x grid; ADMIL
views every tile at 20x through PriorNet and encodes the k it ranks highest; EAGLE views every
tile at 20x through CTransPath and CHIEF and encodes the k they rank highest; attention sampling
reads the thumbnail and encodes the k tiles it draws (k = 64 and 4, its trained budgets); the
thumbnail classifier reads the thumbnail only. A budget larger than the slide reads the whole
slide. The budgets k of the selections are those of
``--budgets``, 4 to 64 by default. ``--deploy K`` also counts two models at K tiles, a budget
they were not trained for: attention sampling drawing K tiles with its model trained at 64, and
ZoomMIL's model trained at k = 16 zooming into K/4 cells per level (``ZoomMIL, k = K/4``, the
counts its evaluation at K saved in ``evaluation_<K>``).

Writes ``<out>_per_slide.csv`` (one row per test slide, fold and method) and ``<out>.csv``
(per method: slides, then the mean, median and 90th percentile of each count, and the encoder
passes as a fraction of the full bag's, the ratio of the means).

Usage::

    PYTHONPATH=src python scripts/cost_counts.py --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --out "$IXTLI_OUTPUT/cost/tcga_brca_er_counts"
    PYTHONPATH=src python scripts/cost_counts.py --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --budgets 4,8,16,32,64,128,256 --out "$IXTLI_OUTPUT/cost/tcga_brca_er_counts_k256"
    PYTHONPATH=src python scripts/cost_counts.py --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --budgets 4,8,16,32,64,128,256 --deploy 256 --out "$IXTLI_OUTPUT/cost/tcga_brca_er_counts_deploy256"
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels

BUDGETS = (4, 8, 16, 32, 64)
COUNTS = ['thumbnails', 'views_1.25x', 'views_20x', 'passes_5x', 'passes_10x', 'passes_20x', 'passes']


def rows_of(n, n5=None, n10=None, budgets=BUDGETS, deploy=None):
    """The counts of every method with a fixed rule, for a slide of n tiles at 20x (n5 at 5x and
    n10 at 10x), the selections at each of ``budgets``, attention sampling at 64, 4 and
    ``deploy``."""
    out = {'every tile (full-bag MIL)': {'passes_20x': n}}
    for k in budgets:
        m = min(k, n)
        out[f'ixtli, k = {k}'] = {'thumbnails': 1, 'passes_20x': m}
        out[f'random or grid, k = {k}'] = {'passes_20x': m}
        out[f'haematoxylin, k = {k}'] = {'thumbnails': 1, 'passes_20x': m}
        out[f'attention oracle, k = {k}'] = {'passes_20x': n}
        out[f'ADMIL, k = {k}'] = {'views_20x': n, 'passes_20x': m}
        out[f'EAGLE, k = {k}'] = {'views_20x': n, 'passes_20x': m}
        if k in (64, 4) or k == deploy:
            out[f'attention sampling, k = {k}'] = {'thumbnails': 1, 'passes_20x': m}
    out['thumbnail CNN'] = {'thumbnails': 1}
    if n5 is not None:
        out['LRMIL proxy (every 5x cell)'] = {'passes_5x': n5}
    if n10 is not None:
        out['LRMIL proxy (every 10x cell)'] = {'passes_10x': n10}
    return out


def saved_counts(root, cohort, run, strategy, fold, evaluation='evaluation', budget=None):
    """Per-slide arrays an evaluation saved, keyed by slide id, at one of its budgets (the first
    when ``budget`` is None); empty if the fold is missing."""
    path = os.path.join(root, cohort.name, run, evaluation, 'predictions', f'fold_{fold}_{strategy}.npz')
    if not os.path.exists(path):
        return {}
    z = np.load(path)
    n = len(z['slide_ids'])
    b = 0 if budget is None else list(z['budgets']).index(budget)
    # One value per slide; the ZoomMIL counts at 10x and 20x carry a leading budget axis.
    per_slide = {k: z[k].reshape(-1, n)[b if z[k].ndim > 1 else 0]
                 for k in ('tiles_5x', 'tiles_10x', 'tiles_20x', 'kept') if k in z.files}
    return {sid: {k: v[i] for k, v in per_slide.items()} for i, sid in enumerate(z['slide_ids'])}


def n_rows(path, key='features'):
    with h5py.File(path, 'r') as f:
        return f[key].shape[0] if key in f else f['coords'].shape[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='cohort file; with a competitors block for 5x and the competitors')
    p.add_argument('--out', required=True, help='output path without extension')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--folds', default='0-9')
    p.add_argument('--budgets', default=','.join(map(str, BUDGETS)),
                   help='budgets k of the selections, comma-separated')
    p.add_argument('--deploy', type=int, default=None,
                   help='one of the budgets, at which attention sampling and ZoomMIL k = 16 are counted too')
    args = p.parse_args(argv)
    budgets = tuple(int(k) for k in args.budgets.split(','))
    if args.deploy is not None and args.deploy not in budgets:
        p.error('--deploy must be one of --budgets')
    cohort = config.load_cohort(args.cohort)
    root = config.output_root(args.output_root)
    labels = read_labels(cohort)
    has_5x = bool(getattr(cohort, 'competitors', None)) and 'features_5x' in cohort.competitors
    has_10x = bool(getattr(cohort, 'competitors', None)) and 'features_10x' in cohort.competitors
    a, b = (int(x) for x in args.folds.split('-'))
    rows = []
    for fold in range(a, b + 1):
        zoom = {k: saved_counts(root, cohort, f'zoommil_k{k}', 'zoommil', fold) for k in (16, 4)}
        if args.deploy is not None:
            zoom[args.deploy // 4] = saved_counts(root, cohort, 'zoommil_k16', 'zoommil', fold,
                                                  f'evaluation_{args.deploy}', args.deploy)
        hd = saved_counts(root, cohort, 'hdmil', 'hdmil_threshold', fold)
        for s in fold_slides(cohort, fold, ['test'], labels):
            n = n_rows(s.features, cohort.feature_key)
            n5 = n_rows(cohort.competitor_path('features_5x', s.slide_id)) if has_5x else None
            n10 = n_rows(cohort.competitor_path('features_10x', s.slide_id)) if has_10x else None
            methods = rows_of(n, n5, n10, budgets, args.deploy)
            for k, saved in zoom.items():
                if s.slide_id in saved:
                    c = saved[s.slide_id]
                    methods[f'ZoomMIL, k = {k}'] = {'passes_5x': c['tiles_5x'], 'passes_10x': c['tiles_10x'],
                                                    'passes_20x': c['tiles_20x']}
            if s.slide_id in hd:
                methods['HDMIL (its threshold)'] = {'views_1.25x': n, 'passes_20x': hd[s.slide_id]['kept']}
                for k in budgets:
                    methods[f'HDMIL top-k, k = {k}'] = {'views_1.25x': n, 'passes_20x': min(k, n)}
            for method, c in methods.items():
                row = {'cohort': cohort.name, 'fold': fold, 'slide_id': s.slide_id, 'n_tiles_20x': n,
                       'method': method, **{k: int(c.get(k, 0)) for k in COUNTS[:-1]}}
                row['passes'] = row['passes_5x'] + row['passes_10x'] + row['passes_20x']
                rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.to_csv(args.out + '_per_slide.csv', index=False)
    order = list(dict.fromkeys(df['method']))
    full = df[df.method == 'every tile (full-bag MIL)']['passes'].mean()
    summary = []
    for method in order:
        g = df[df.method == method]
        row = {'method': method, 'slides': len(g)}
        for c in COUNTS:
            row[f'{c}_mean'] = round(g[c].mean(), 1)
            row[f'{c}_median'] = g[c].median()
            row[f'{c}_p90'] = round(g[c].quantile(0.9), 1)
        row['passes_fraction_of_full_bag'] = round(g['passes'].mean() / full, 4)
        summary.append(row)
    pd.DataFrame(summary).to_csv(args.out + '.csv', index=False)
    show = pd.DataFrame(summary)[['method', 'slides', 'thumbnails_mean', 'views_1.25x_mean', 'views_20x_mean', 'passes_5x_mean',
                                  'passes_10x_mean', 'passes_20x_mean', 'passes_mean', 'passes_median',
                                  'passes_p90', 'passes_fraction_of_full_bag']]
    with pd.option_context('display.width', 250, 'display.max_rows', 100):
        print(f'{cohort.name}: {df.slide_id.nunique()} test slides over {df.fold.nunique()} folds')
        print(show.to_string(index=False))


if __name__ == '__main__':
    main()
