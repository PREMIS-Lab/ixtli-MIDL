"""AUROC of each lesion size against the negative slides, from saved predictions.

CAMELYON17 labels each slide by its largest lesion: isolated tumour cells (``itc``), a
micro-metastasis (``micro``), a macro-metastasis (``macro``), or none (``negative``). For
one or more evaluation directories (``ixtli-evaluate``), every fold, strategy and budget,
the AUROC of the metastasis class is computed on the negative slides against the slides of
one lesion group at a time, and against every positive slide (``all``, the AUROC of the
evaluation itself). Each draw gives one AUROC; the draws are averaged within a fold, and the
folds are summarised by their mean and standard deviation. A fold without slides of a group
gives no value for that group.

Outputs, in each evaluation directory, or combined under ``--out``:

``lesion_size_folds.csv``
    One row per fold, strategy, budget and group: the AUROC averaged over the draws, its
    standard deviation over the draws, and the number of negative and lesion slides.
``lesion_size.csv``
    One row per strategy, budget and group: the mean and standard deviation (ddof 0) of
    the fold AUROCs, the number of folds with a value, and the slides summed over folds.

Usage::

    python scripts/lesion_size_auroc.py \\
        --evaluation /outputs/camelyon17/ixtli_seed32/evaluation /outputs/camelyon17/clam/evaluation
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from ixtli.data.cohort import slide_id  # noqa: E402
from ixtli_experiments.evaluate.strategies import STRATEGIES  # noqa: E402

LABELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'cohorts', 'camelyon17',
                      'labels.csv')


def auroc_by_draw(scores, positive):
    """AUROC of each row of ``scores`` [draws, slides] for the binary labels ``positive``.

    The Mann-Whitney statistic with average ranks for ties, which equals
    ``sklearn.metrics.roc_auc_score`` on each row; nan when one class is absent.
    """
    pos = np.asarray(positive, dtype=bool)
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return np.full(len(scores), np.nan)
    ranks = rankdata(scores, axis=1)
    return (ranks[:, pos].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def read_stages(path, column):
    """Lesion group of every slide of the label table, keyed by slide id."""
    df = pd.read_csv(path, dtype={'slide_id': str})
    if column not in df.columns:
        raise SystemExit(f'{path}: no column {column!r}')
    return dict(zip(df['slide_id'].map(slide_id), df[column].astype(str)))


def fold_rows(path, stages, negative, groups):
    """AUROC of each lesion group against the negatives, per budget, for one predictions file."""
    d = np.load(path)
    probs, y = d['probs'], d['labels']                                  # [B, S, T, C]
    if probs.shape[-1] != 2:
        raise SystemExit(f'{path}: {probs.shape[-1]} classes; the lesion groups need two')
    ids = [slide_id(s) for s in d['slide_ids']]
    missing = [s for s in ids if s not in stages]
    if missing:
        raise SystemExit(f'{path}: {len(missing)} slides without a lesion group, e.g. {missing[0]}')
    stage = np.array([stages[s] for s in ids])
    neg = stage == negative
    if (y[neg] != 0).any() or (y[~neg] != 1).any():
        raise SystemExit(f'{path}: the labels disagree with the lesion groups')
    rows = []
    for group in list(groups) + ['all']:
        member = ~neg if group == 'all' else stage == group
        keep = neg | member
        for bi, b in enumerate(d['budgets']):
            per_draw = auroc_by_draw(probs[bi][keep, :, 1].T, member[keep])
            rows.append({'k': int(b), 'group': group,
                         'auroc': float(np.mean(per_draw)),
                         'auroc_std_draws': float(np.std(per_draw)),
                         'negatives': int(neg.sum()), 'lesions': int(member.sum())})
    return rows


def evaluation_tables(directory, stages, negative, groups):
    """Per-fold and summary tables of one evaluation directory."""
    rows = []
    for path in sorted(glob.glob(os.path.join(directory, 'predictions', 'fold_*.npz'))):
        m = re.fullmatch(r'fold_(\d+)_(\w+)\.npz', os.path.basename(path))
        if not m or m.group(2) not in STRATEGIES:
            continue
        fold, strategy = int(m.group(1)), m.group(2)
        rows += [{'fold': fold, 'strategy': strategy, **r}
                 for r in fold_rows(path, stages, negative, groups)]
    if not rows:
        raise SystemExit(f'no predictions in {directory}')
    folds = pd.DataFrame(rows)
    summary = (folds.groupby(['strategy', 'k', 'group'])
               .agg(auroc=('auroc', 'mean'), auroc_std=('auroc', lambda a: a.std(ddof=0)),
                    folds=('auroc', 'count'), negatives=('negatives', 'sum'),
                    lesions=('lesions', 'sum'))
               .reset_index())
    rank = {'strategy': {s: i for i, s in enumerate(STRATEGIES)},
            'group': {g: i for i, g in enumerate(list(groups) + ['all'])}}

    def key(column):
        # Strategies and groups in table order; budgets from every tile down to the fewest.
        if column.name in rank:
            return column.map(rank[column.name])
        return -column.replace(0, 10 ** 9) if column.name == 'k' else column

    summary = summary.sort_values(['strategy', 'k', 'group'], key=key, ignore_index=True)
    folds = folds.sort_values(['fold', 'strategy', 'k', 'group'], key=key, ignore_index=True)
    return folds, summary


def compact(summary, groups, budgets):
    """Mean ± standard deviation over folds, one row per strategy and budget."""
    shown = summary[summary.k.isin(budgets)].copy()
    shown['cell'] = [f'{a:.3f}±{s:.3f}' if np.isfinite(a) else '-'
                     for a, s in zip(shown.auroc, shown.auroc_std)]
    table = shown.pivot_table(index=['strategy', 'k'], columns='group', values='cell',
                              aggfunc='first', sort=False)
    return table[[g for g in list(groups) + ['all'] if g in table.columns]]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--evaluation', nargs='+', required=True,
                   help='evaluation directories of ixtli-evaluate')
    p.add_argument('--labels', default=LABELS,
                   help='label table with the lesion group of each slide')
    p.add_argument('--column', default='stage', help='column of the lesion group')
    p.add_argument('--negative', default='negative', help='group of the negative slides')
    p.add_argument('--groups', default='itc,micro,macro', help='lesion groups, in table order')
    p.add_argument('--show', default='0,64,16,4', help='budgets printed in the table')
    p.add_argument('--out', default=None,
                   help='directory of combined tables; by default each evaluation directory')
    args = p.parse_args(argv)
    groups = [g.strip() for g in args.groups.split(',') if g.strip()]
    show = [int(b) for b in args.show.split(',')]
    stages = read_stages(args.labels, args.column)
    unknown = set(stages.values()) - set(groups) - {args.negative}
    if unknown:
        raise SystemExit(f'{args.labels}: groups {sorted(unknown)} are neither negative '
                         'nor in --groups')

    all_folds, all_summary = [], []
    for directory in args.evaluation:
        directory = os.path.abspath(directory)
        folds, summary = evaluation_tables(directory, stages, args.negative, groups)
        name = os.path.relpath(directory, os.path.dirname(os.path.dirname(directory)))
        if args.out is None:
            folds.to_csv(os.path.join(directory, 'lesion_size_folds.csv'), index=False)
            summary.to_csv(os.path.join(directory, 'lesion_size.csv'), index=False)
        all_folds.append(folds.assign(evaluation=directory))
        all_summary.append(summary.assign(evaluation=directory))
        n = summary[summary.group == 'all'].iloc[0]
        print(f'\n{name}: {folds.fold.nunique()} folds, {n.negatives} negative and '
              f'{n.lesions} positive slides; AUROC against the negatives, mean±std over folds')
        print(compact(summary, groups, show).to_string())
    if args.out is not None:
        os.makedirs(args.out, exist_ok=True)
        pd.concat(all_folds).to_csv(os.path.join(args.out, 'lesion_size_folds.csv'), index=False)
        pd.concat(all_summary).to_csv(os.path.join(args.out, 'lesion_size.csv'), index=False)


if __name__ == '__main__':
    main()
