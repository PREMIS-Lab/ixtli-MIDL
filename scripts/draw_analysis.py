"""Variance of a stochastic strategy over its draws, from saved predictions.

For one evaluation directory (``ixtli-evaluate``) and one stochastic strategy, with the
draws per slide saved in ``predictions/fold_{k}_{strategy}.npz``:

``m_draws.csv``
    AUROC when the class probabilities of m draws are averaged per slide, for m in
    ``--m``: the draws of each slide are split into disjoint groups of m, the AUROC of each
    group is computed, and the groups are averaged. One row per fold, budget and m.
``spread.csv``
    Per fold and budget: the mean over slides of the standard deviation of the probability
    of the true class across draws; the fraction of slides whose predicted class is not the
    same in every draw (decision flips); the mean fraction of draws that disagree with the
    slide's majority class; the standard deviation of AUROC across draws.
``summary.csv``
    Means over folds of both tables, with the standard deviation of AUROC across folds
    beside the one across draws.

Usage::

    python scripts/draw_analysis.py --evaluation /outputs/tcga_brca_er/ixtli_seed32/evaluation \\
        --strategy selector_sample --out /outputs/tcga_brca_er/ixtli_seed32/draws
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd

from ixtli.metrics import auroc


def fold_tables(path, ms):
    d = np.load(path)
    probs, y = d['probs'], d['labels']                                  # [B, S, T, C]
    m_rows, s_rows = [], []
    for bi, b in enumerate(d['budgets']):
        p = probs[bi]                                                   # [S, T, C]
        t = p.shape[1]
        per_draw = [auroc(list(y), list(p[:, j])) for j in range(t)]
        for m in ms:
            if m > t:
                continue
            groups = [p[:, g * m:(g + 1) * m].mean(1) for g in range(t // m)]
            m_rows.append({'k': int(b), 'm': m, 'groups': len(groups),
                           'auroc': float(np.mean([auroc(list(y), list(q)) for q in groups]))})
        true = p[np.arange(len(y)), :, y]                               # [S, T]
        pred = p.argmax(2)                                              # [S, T]
        majority = np.array([np.bincount(r, minlength=p.shape[2]).argmax() for r in pred])
        s_rows.append({'k': int(b), 'draws': t,
                       'true_class_prob_std': float(true.std(1).mean()),
                       'slides_with_flips': float((pred != pred[:, :1]).any(1).mean()),
                       'draws_against_majority': float((pred != majority[:, None]).mean()),
                       'auroc_std_over_draws': float(np.std(per_draw))})
    return pd.DataFrame(m_rows), pd.DataFrame(s_rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--evaluation', required=True, help='evaluation directory of ixtli-evaluate')
    p.add_argument('--strategy', default='selector_sample')
    p.add_argument('--m', default='1,2,4,8', help='draws averaged per slide')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)
    ms = [int(v) for v in args.m.split(',')]

    paths = sorted(glob.glob(os.path.join(args.evaluation, 'predictions', f'fold_*_{args.strategy}.npz')))
    if not paths:
        raise SystemExit(f'no predictions of {args.strategy} in {args.evaluation}')
    m_all, s_all = [], []
    for path in paths:
        fold = int(re.search(r'fold_(\d+)_', os.path.basename(path)).group(1))
        m_tab, s_tab = fold_tables(path, ms)
        m_all.append(m_tab.assign(fold=fold))
        s_all.append(s_tab.assign(fold=fold))
    m_all, s_all = pd.concat(m_all), pd.concat(s_all)

    single = m_all[m_all.m == 1].groupby('k').auroc
    summary = (m_all.pivot_table(index='k', columns='m', values='auroc', aggfunc='mean')
               .add_prefix('auroc_m').reset_index())
    spread = s_all.groupby('k')[['true_class_prob_std', 'slides_with_flips', 'draws_against_majority',
                                 'auroc_std_over_draws']].mean().reset_index()
    summary = summary.merge(spread, on='k')
    summary['auroc_std_over_folds'] = summary.k.map(single.std(ddof=0))
    summary = summary.sort_values('k', key=lambda k: k.replace(0, 10 ** 9), ascending=False)

    os.makedirs(args.out, exist_ok=True)
    m_all.to_csv(os.path.join(args.out, 'm_draws.csv'), index=False)
    s_all.to_csv(os.path.join(args.out, 'spread.csv'), index=False)
    summary.to_csv(os.path.join(args.out, 'summary.csv'), index=False)
    print(f'{args.strategy}, {len(paths)} folds -> {args.out}')
    print(summary.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
