"""Training curves of a run, one panel per quantity and one line per fold.

Reads the ``history_fold_{k}.csv`` files of an ixtli run (training loss, validation loss,
validation AUROC) or of a baseline run. The training loss of ixtli is the full objective:
the mean cross-entropy of the training budgets plus the alignment term. The validation
loss and AUROC are classification from a hard draw at the deployment budget. The epoch
each fold kept, the one with the lowest validation loss, is marked with a star.

Usage::

    ixtli-plot-training --run /path/to/outputs/tcga_brca_er/ixtli_seed32 --out training.png
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = '#1A1720', '#6B6577', '#EFEDF2'
PANELS = (('train_loss', 'Training loss'), ('val_loss', 'Validation loss'),
          ('val_auroc', 'Validation AUROC'))


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-plot-training', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, help='run directory')
    p.add_argument('--title', default='')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.run, 'history_fold_*.csv')),
                   key=lambda f: int(f.rsplit('_', 1)[1].split('.')[0]))
    if not files:
        raise SystemExit(f'no history_fold_*.csv in {args.run}')
    cmap = plt.get_cmap('tab10')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, path in enumerate(files):
        h = pd.read_csv(path)
        best = h['val_loss'].idxmin()
        fold = int(path.rsplit('_', 1)[1].split('.')[0])
        for ax, (col, _) in zip(axes, PANELS):
            ax.plot(h['epoch'], h[col], color=cmap(i % 10), lw=1.4, label=f'fold {fold}')
            ax.plot(h['epoch'][best], h[col][best], marker='*', ms=10, color=cmap(i % 10))
    for ax, (_, title) in zip(axes, PANELS):
        ax.set_title(title, fontsize=11, color=INK, loc='left')
        ax.set_xlabel('Epoch', fontsize=10, color=MUTED)
        ax.tick_params(labelsize=9, colors=MUTED, length=0)
        ax.grid(color=GRID, lw=0.9)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[-1].legend(fontsize=8, frameon=False, ncol=2)
    if args.title:
        fig.suptitle(args.title, fontsize=13, x=0.008, y=1.02, ha='left', color=INK)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor='white', bbox_inches='tight')
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
