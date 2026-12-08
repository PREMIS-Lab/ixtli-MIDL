"""Confusion matrices of the predicted class on the five cohorts.

One column per cohort, one row per model: the full-bag ABMIL with every tile and ixtli at 64
and at 4 tiles. Each matrix is row-normalized, the share of the slides of a true class given
each predicted class (the class of highest probability), from the counts in
``<root>/stats/<cohort>_confusion.csv`` (``scripts/result_statistics.py``: the ten folds pooled,
the counts averaged over the draws). The share is written in every cell; the colour is the
same share.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import style

SHORT = {'negative': 'neg.', 'metastasis': 'met.'}       # names too long for a 2 x 2 matrix
ROWS = [('ABMIL, every tile', 'all', 'Full bag (ABMIL)'), ('ixtli', str(style.DEPLOY), f'Ixtli, {style.DEPLOY} tiles'),
        ('ixtli', '4', 'Ixtli, 4 tiles')]


def classes(cohort):
    path = os.path.join(style.HERE, '..', '..', 'cohorts', cohort, 'cohort.yaml')
    with open(path) as fh:
        return [SHORT.get(str(c), str(c)).replace('-', '−') for c in yaml.safe_load(fh)['classes']]


def main():
    style.setup()
    cohorts = list(style.COHORTS)
    sizes = [len(classes(c)) for c in cohorts]
    fig, axes = plt.subplots(len(ROWS), len(cohorts), figsize=(style.DOUBLE, 5.0),
                             gridspec_kw={'width_ratios': sizes})
    for j, cohort in enumerate(cohorts):
        cm_all = pd.read_csv(os.path.join(style.ROOT, style.STATS, f'{cohort}_confusion.csv'))
        names = classes(cohort)
        k = len(names)
        for i, (method, tiles, label) in enumerate(ROWS):
            ax = axes[i][j]
            d = cm_all[(cm_all.method == method) & (cm_all.tiles.astype(str) == tiles)]
            cm = np.zeros((k, k))
            for r in d.itertuples():
                cm[int(r.true), int(r.predicted)] = r.count
            share = cm / np.maximum(cm.sum(1, keepdims=True), 1e-9)
            ax.imshow(share, cmap='Blues', vmin=0, vmax=1, interpolation='none')
            for a in range(k):
                for b in range(k):
                    ax.text(b, a, f'{share[a, b]:.2f}', ha='center', va='center', fontsize=6.5 if k > 3 else 7.5,
                            color='white' if share[a, b] > 0.6 else '#222222')
            ax.set_xticks(range(k))
            ax.set_yticks(range(k))
            ax.set_xticklabels(names if i == len(ROWS) - 1 else [], fontsize=7, rotation=45 if k > 3 else 0,
                               ha='right' if k > 3 else 'center', rotation_mode='anchor')
            ax.set_yticklabels(names, fontsize=7)
            ax.tick_params(length=0, pad=1.5)
            for side in ax.spines.values():
                side.set_visible(False)
            if i == 0:
                ax.set_title(style.COHORTS[cohort], fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f'{label}\ntrue class', fontsize=8)
            if i == len(ROWS) - 1:
                ax.set_xlabel('predicted', fontsize=7.5, labelpad=1.5)
            print(f'{cohort:13s} {label:18s} diagonal ' + ' '.join(f'{v:.2f}' for v in np.diag(share)))
    fig.subplots_adjust(left=0.1, right=0.995, top=0.95, bottom=0.08, wspace=0.45, hspace=0.12)
    style.save(fig, 'confusion')


if __name__ == '__main__':
    main()
