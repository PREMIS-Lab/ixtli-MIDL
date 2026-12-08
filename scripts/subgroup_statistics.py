"""AUROC by centre of origin, from the saved predictions, on the cohorts that record it.

The slides of TCGA-BRCA ER come from many tissue source sites, the two characters after
``TCGA-`` in the slide name; those of CAMELYON17 from five centres, the ``center`` column of its
label table. For each centre with at least ``--min-slides`` slides and ``--min-per-class`` of each
class, and for the full-bag ABMIL, ixtli at the deployment budget (``--deploy``, 64 tiles by
default) and at 4 tiles and random tiles at 4, the pooled test AUROC of the centre's slides (the
ten folds pooled, averaged over the draws) with its 95% bootstrap interval, resampling the
centre's patients (``--groups``), as ``scripts/result_statistics.py`` does for the whole cohort.

Writes ``<out>_subgroups.csv``.

Usage::

    python scripts/subgroup_statistics.py --cohort tcga_brca_er --groups cohorts/tcga_brca_er/labels.csv \\
        --out "$IXTLI_OUTPUT/stats/tcga_brca_er"
    python scripts/subgroup_statistics.py --cohort camelyon17 --groups cohorts/camelyon17/labels.csv \\
        --centres cohorts/camelyon17/labels.csv --out "$IXTLI_OUTPUT/stats/camelyon17"
    python scripts/subgroup_statistics.py --cohort tcga_brca_er --groups cohorts/tcga_brca_er/labels.csv \\
        --deploy 256 --out "$IXTLI_OUTPUT/stats_k256/tcga_brca_er"
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from result_statistics import DEPLOY, auroc_draws, cluster_resamples, load, read_groups  # noqa: E402

from ixtli import config  # noqa: E402

# Rows: name, run directory, strategy and budget; ``DEPLOY`` (64) is read at ``--deploy``.
ROWS = [('ABMIL, every tile', '{c}/abmil_nodropout', 'random', 0),
        ('ixtli', '{c}/ixtli_temp05_seed32', 'selector_sample', DEPLOY),
        ('ixtli', '{c}/ixtli_temp05_seed32', 'selector_sample', 4),
        ('random tiles, ABMIL', '{c}/abmil_nodropout', 'random', 4)]


def centre_of(ids, table):
    """Centre of every slide: the ``center`` column of ``table`` if given, else the tissue source
    site of a TCGA slide name."""
    if table:
        df = pd.read_csv(table, dtype=str)
        lookup = dict(zip(df.slide_id.str.strip(), df.center.str.strip()))
        return np.array([lookup.get(i, '?') for i in ids])
    return np.array([i.split('-')[1] if i.startswith('TCGA-') else '?' for i in ids])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--out', required=True, help='output path without extension')
    p.add_argument('--groups', default=None, help='label table with the patient (or case_id) of every slide')
    p.add_argument('--centres', default=None, help='label table with a center column; default the TCGA site')
    p.add_argument('--min-slides', type=int, default=20)
    p.add_argument('--min-per-class', type=int, default=5)
    p.add_argument('--resamples', type=int, default=1000)
    p.add_argument('--seed', type=int, default=32)
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--deploy', type=int, default=DEPLOY, help='deployment budget: ixtli read at this budget')
    args = p.parse_args(argv)
    root = config.output_root(args.output_root)
    groups, _ = read_groups(args.groups) if args.groups else ({}, 'slide_id')
    out = []
    for name, run, strategy, b in ROWS:
        b = args.deploy if b == DEPLOY else b
        d = load(root, run.format(c=args.cohort), strategy, b)
        if d is None:
            print(f'{name} at {b}: no predictions', flush=True)
            continue
        ids, y, prob, _ = d
        centre = centre_of(ids, args.centres)
        for c in sorted(set(centre)):
            sel = np.flatnonzero(centre == c)
            counts = np.bincount(y[sel], minlength=prob.shape[2])
            if len(sel) < args.min_slides or counts.min() < args.min_per_class:
                continue
            point = auroc_draws(y[sel], prob[sel]).mean()
            with warnings.catch_warnings():           # a resample of one class has no AUROC: left out
                warnings.simplefilter('ignore', RuntimeWarning)
                res = np.array([auroc_draws(y[sel][i], prob[sel][i]).mean()
                                for i in cluster_resamples(ids[sel], groups, args.resamples, args.seed)])
            out.append({'cohort': args.cohort, 'centre': c, 'method': name, 'tiles': 'all' if b == 0 else b,
                        'slides': len(sel), 'positives': int(counts[1]) if len(counts) == 2 else np.nan,
                        'auroc': point, 'ci_low': np.nanpercentile(res, 2.5), 'ci_high': np.nanpercentile(res, 97.5)})
            print(f'{name:22s} {b!s:>4s}  centre {c:>4s}  {len(sel):4d} slides  AUROC {point:.3f} '
                  f'[{out[-1]["ci_low"]:.3f}, {out[-1]["ci_high"]:.3f}]', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(out).round(4).to_csv(args.out + '_subgroups.csv', index=False)


if __name__ == '__main__':
    main()
