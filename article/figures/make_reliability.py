"""Reliability diagrams of the five cohorts: accuracy against confidence of the predicted class.

One panel per cohort. For the full-bag ABMIL (every tile) and, at 64 tiles, ixtli, attention
sampling and ADMIL (on the cohorts where it ran), the test predictions of the ten folds are pooled, every draw
counted (30 draws for the methods that draw), and split into the 15 equal-width bins of the
confidence of the predicted class that the expected calibration error uses; a marker is drawn
at the mean confidence and the accuracy of every bin that holds at least 1% of the
predictions. The diagonal is perfect calibration. The predictions are read as
``scripts/result_statistics.py`` reads them; the ECE of each line is printed and matches
``stats/<cohort>_rows.csv``.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import style

sys.path.insert(0, os.path.join(style.HERE, '..', '..', 'scripts'))
from result_statistics import load  # noqa: E402

BINS = 15
MIN_SHARE = 0.01
LINES = [('full', 'abmil_nodropout', 'random', 0, 'Full bag (ABMIL)', '--'),
         ('ixtli', 'ixtli_temp05_seed32', 'selector_sample', style.DEPLOY, f'Ixtli, {style.DEPLOY} tiles', '-'),
         ('ats', 'ats', 'ats', style.DEPLOY, f'Attention sampling, {style.DEPLOY} tiles', '-'),
         ('admil', 'admil', 'admil', style.DEPLOY, f'ADMIL, {style.DEPLOY} tiles', '-')]


def reliability(y, p):
    """Mean confidence, accuracy and share of the predictions of every non-empty bin, every draw
    counted, and the ECE averaged over the draws."""
    conf, correct = p.max(2), p.argmax(2) == y[:, None]
    b = np.minimum((conf * BINS).astype(int), BINS - 1)
    share = np.bincount(b.ravel(), minlength=BINS) / b.size
    keep = share > 0
    mean_conf = np.bincount(b.ravel(), weights=conf.ravel(), minlength=BINS)[keep] / (share[keep] * b.size)
    acc = np.bincount(b.ravel(), weights=correct.ravel().astype(float), minlength=BINS)[keep] / (share[keep] * b.size)
    ece = np.mean([sum(abs(correct[b[:, t] == k, t].mean() - conf[b[:, t] == k, t].mean()) * (b[:, t] == k).mean()
                       for k in range(BINS) if (b[:, t] == k).any()) for t in range(p.shape[1])])
    return mean_conf, acc, share[keep], ece


def main():
    style.setup()
    cohorts = list(style.COHORTS)
    fig, axes = plt.subplots(1, len(cohorts), figsize=(style.DOUBLE, 1.9), sharey=True)
    for ax, cohort in zip(axes, cohorts):
        ax.plot([0, 1], [0, 1], color='#bbbbbb', lw=0.8, zorder=1)
        n_classes = 2
        for key, run, strategy, k, label, ls in LINES:
            # attention sampling is its model trained at 64 tiles, at every budget, as elsewhere
            d = load(style.ROOT, f'{cohort}/{run}', strategy, k, 'evaluation_trained_k64' if key == 'ats' else 'evaluation')
            if d is None:
                print(f'{cohort} {label}: missing')
                continue
            _, y, p, _ = d
            n_classes = p.shape[2]
            x, a, share, ece = reliability(y, p)
            big = share >= MIN_SHARE
            spec = style.METHODS[key]
            ax.plot(x[big], a[big], color=spec['color'], ls=ls, marker=spec['marker'], ms=2.2, lw=0.8,
                    label=label, zorder=3)
            print(f'{cohort:13s} {label:22s} ECE {ece:.4f}  bins {big.sum()}')
        ax.set_xlim(1 / n_classes - 0.02, 1.0)           # the predicted class has at least 1/K
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel('Confidence')
        ax.set_title(style.COHORTS[cohort])
        ax.grid(color='#eeeeee', lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Accuracy')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(left=0.06, right=0.995, top=0.89, bottom=0.33, wspace=0.12)
    style.legend_under(fig, axes, handles, labels, ncol=4, handlelength=2.4, columnspacing=1.4)
    style.save(fig, 'reliability')


if __name__ == '__main__':
    main()
