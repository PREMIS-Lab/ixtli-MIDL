"""Degradation curves: test AUROC against the number of tiles encoded per slide.

Each curve is one strategy of one evaluation directory (``ixtli_experiments.evaluate.degradation``),
averaged over the folds; a curve is drawn only when every fold is present. The first curve
carries a band: the standard deviation of AUROC over the draws, averaged over the folds.
A dashed line marks the AUROC of ``--reference`` with every tile. Each legend entry gives
the AUROC at ``--mark`` tiles.

Usage::

    ixtli-plot-degradation --folds 10 \\
        --curve runs/ixtli_seed32/evaluation:selector_sample:ixtli \\
        --curve runs/clam/evaluation:attention_sample:"CLAM attention (every tile encoded)" \\
        --curve runs/clam/evaluation:random:"random tiles" \\
        --reference runs/clam/evaluation --title "TCGA-BRCA ER status" --out brca.png
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

INK, MUTED, GRID = '#1A1720', '#6B6577', '#EFEDF2'
COLOURS = ['#c0392b', '#8a9096', '#8a9096', '#2a78d6', '#1baf7a', '#7A1FA2']
STYLES = ['-', '-', ':', '--', '--', '--']


def fold_table(directory, strategy, folds, column='auroc'):
    """Values of ``column`` by fold and budget, or None when a fold is missing."""
    files = sorted(glob.glob(os.path.join(directory, 'fold_*_metrics.csv')))
    if len(files) < folds:
        print(f'left out, {len(files)} of {folds} folds: {directory}')
        return None
    df = pd.concat([pd.read_csv(f).assign(fold=int(os.path.basename(f).split('_')[1]))
                    for f in files])
    df = df[df.strategy == strategy]
    if df.empty:
        print(f'left out, no {strategy} in {directory}')
        return None
    return df.set_index(['fold', 'k'])[column].unstack('k')


def parse_curve(text):
    directory, strategy, *label = text.split(':', 2)
    return directory, strategy, label[0] if label else strategy


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-plot-degradation', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--curve', action='append', required=True,
                   help='DIRECTORY:STRATEGY[:LABEL]; repeat for several')
    p.add_argument('--reference', default=None,
                   help='evaluation directory whose random strategy at budget 0 gives the dashed line')
    p.add_argument('--folds', type=int, default=10)
    p.add_argument('--mark', type=int, default=64, help='budget quoted in the legend')
    p.add_argument('--title', default='')
    p.add_argument('--out', required=True)
    args = p.parse_args(argv)

    curves = [parse_curve(c) for c in args.curve]
    fig, ax = plt.subplots(figsize=(11, 6.6))
    ks = None
    for i, (directory, strategy, label) in enumerate(curves):
        table = fold_table(directory, strategy, args.folds)
        if table is None:
            continue
        mean = table.mean()
        budgets = sorted(k for k in mean.index if k != 0)
        ks = ks or budgets
        full = max(budgets) * 2
        x = [full] + budgets[::-1]
        y = [mean[0]] + [mean[k] for k in budgets[::-1]]
        colour, style = COLOURS[i % len(COLOURS)], STYLES[i % len(STYLES)]
        if i == 0:
            sd = fold_table(directory, strategy, args.folds, 'auroc_std').mean()
            s = [sd[0]] + [sd[k] for k in budgets[::-1]]
            ax.fill_between(x, [a - b for a, b in zip(y, s)], [a + b for a, b in zip(y, s)],
                            color=colour, alpha=0.13, linewidth=0, zorder=1)
        mark = f'   {mean[args.mark]:.3f} at {args.mark}' if args.mark in mean.index else ''
        ax.plot(x, y, color=colour, ls=style, lw=3.4 if i == 0 else 1.8, marker='o', ms=4,
                label=f'{label}{mark}', zorder=5 if i == 0 else 3)
    if ks is None:
        raise SystemExit('no complete curve to draw')
    if args.reference:
        ref = fold_table(args.reference, 'random', args.folds)
        if ref is not None:
            level = ref.mean()[0]
            ax.axhline(level, color='#2B2F33', ls='--', lw=1.2, zorder=1)
            ax.text(min(ks), level + 0.002, 'reference, every tile', fontsize=9, color=MUTED,
                    va='bottom', ha='right')
    full = max(ks) * 2
    ax.set_xscale('log')
    ax.invert_xaxis()
    ticks = [full] + [k for k in (1024, 256, 64, 16, 4) if k in ks]
    ax.set_xticks(ticks)
    ax.set_xticklabels(['all'] + [str(k) for k in ticks[1:]])
    ax.set_xlabel('Tiles encoded per slide', fontsize=11, color=MUTED, labelpad=6)
    ax.set_ylabel('Test AUROC', fontsize=11, color=MUTED, labelpad=6)
    ax.tick_params(labelsize=9.5, colors=MUTED, length=0)
    ax.grid(color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(fontsize=9, loc='lower left', frameon=False, labelcolor=INK)
    if args.title:
        fig.suptitle(args.title, fontsize=13, x=0.008, y=0.985, ha='left', color=INK)
    fig.tight_layout()
    fig.savefig(args.out, dpi=200, facecolor='white', bbox_inches='tight')
    print(f'-> {args.out}')


if __name__ == '__main__':
    main()
