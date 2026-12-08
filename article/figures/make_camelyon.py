"""CAMELYON17 by lesion size: where a selection made on the thumbnail stops working.

Four panels across both columns. The first three plot, for one lesion group each (isolated
tumor cells, micrometastases and macrometastases: the ``itc``, ``micro`` and ``macro``
groups of ``lesion_size.csv``), the AUROC of the metastasis class on the slides of that
group against every negative slide, as a function of the number of tiles classified per
slide: ixtli with the 1024 px thumbnail at T = 0.5 (the default) and at T = 1, ixtli with a
2048 px thumbnail (T = 1, to be read against the 1024 px thumbnail at the same T), ixtli with
CLAM-SB's instance loss (T = 1), random tiles and the oracle attention top-k of the full-bag ABMIL;
the dashed
line is the same full-bag ABMIL fed every tile. The fourth panel plots the fraction of the
chosen tiles that fall inside the annotated lesions of the 49 annotated positive slides,
per selection strategy, with the fraction of lesion tiles among all tiles (chance) dotted.

Numbers come from ``camelyon17/<run>/evaluation/lesion_size.csv``, written by
``scripts/lesion_size_auroc.py`` from the saved predictions (the per-fold AUROC, itself the
mean over 30 draws, averaged over the ten folds) for ``ixtli_temp05_seed32``, ``ixtli_seed32``,
``ixtli_thumb2048_seed32``, ``ixtli_clust_seed32`` and ``abmil_nodropout``, and from
``camelyon17/ixtli_seed32/localisation/summary.csv`` (``ixtli-localisation`` on the T = 1
run, the only run with a localization analysis, drawing at T = 1 on the 1024 px thumbnail),
drawn with the style of that run.
The values drawn at k = 64 and k = 4 are printed.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd

import style

COHORT = 'camelyon17'
GROUPS = {'itc': 'Isolated tumor cells', 'micro': 'Micrometastases', 'macro': 'Macrometastases'}
IXTLI_1024 = dict(style.METHODS['ixtli'], label='Ixtli, 1024 px (T = 0.5)')
IXTLI_1024_T1 = dict(label='Ixtli, 1024 px (T = 1)', color=style.IXTLI_LIGHT, marker='o',
                     ls=(0, (3, 1.5)), markersize=3.2)
IXTLI_2048 = dict(label='Ixtli, 2048 px (T = 1)', color=style.IXTLI_LIGHT, marker='o', ls='-',
                  markerfacecolor='white', markeredgewidth=0.9)
IXTLI_CLAM = dict(label='Ixtli, CLAM-SB head (T = 1)', color='#7f1d1d', marker='s', ls='-',
                  markerfacecolor='white', markeredgewidth=0.9, markersize=3.2)
CHANCE = dict(label='Chance (fraction of lesion tiles)', color=style.DEEP[7], ls=':')
# Curves of the AUROC panels: run, strategy and style. A run without a lesion-size table is
# left out.
AUROC_CURVES = [('ixtli_temp05_seed32', 'selector_sample', IXTLI_1024),
                ('ixtli_seed32', 'selector_sample', IXTLI_1024_T1),
                ('ixtli_thumb2048_seed32', 'selector_sample', IXTLI_2048),
                ('ixtli_clust_seed32', 'selector_sample', IXTLI_CLAM),
                ('abmil_nodropout', 'random', style.METHODS['random']),
                ('abmil_nodropout', 'attention_topk', style.METHODS['oracle'])]
FULL_BAG = ('abmil_nodropout', 'random')               # every tile: the same for every strategy
# Strategies of the localization panel and the style they take.
LOCALIZATION = [('selector_sample', IXTLI_1024_T1), ('random', style.METHODS['random']),
                ('hema_sample', style.METHODS['hema']), ('attention_topk', style.METHODS['oracle'])]
# Legend entries in reading order; matplotlib fills the columns one by one.
LEGEND = [IXTLI_1024, IXTLI_1024_T1, IXTLI_2048, IXTLI_CLAM, style.METHODS['random'], style.METHODS['hema'],
          style.METHODS['oracle'], style.METHODS['full'], CHANCE]
REPORT_AT = [style.DEPLOY, 4]
LABELED = set(style.BUDGETS[::2])                      # the budgets written on the axis carry markers


def lesion_size(run):
    """The lesion-size table of a run's evaluation, or ``None`` when it has not been written."""
    path = os.path.join(style.ROOT, COHORT, run, 'evaluation', 'lesion_size.csv')
    return pd.read_csv(path) if os.path.exists(path) else None


def group_curve(table, strategy, group):
    """AUROC of one strategy and lesion group at every budget, ordered by budget."""
    rows = table[(table.strategy == strategy) & (table.group == group) & (table.k > 0)]
    return rows.sort_values('k').reset_index(drop=True)


def at(frame, k, column):
    """Value of a column at budget ``k``."""
    return float(frame[frame.k == k][column].iloc[0])


def budget_axis(ax):
    """The shared budget axis with every other budget labeled, 1024 and 4096 as 1k and 4k.

    Four panels across a double column leave no room for eleven labels, and 1024 and 4096
    written in full overlap.
    """
    style.budget_axis(ax, every_tile=False, labeled=LABELED, names={1024: '1k', 4096: '4k'})
    ax.set_xlim(style.BUDGETS[0] / 1.5, style.BUDGETS[-1] * 1.5)


def count(ax, n, corner):
    """The number of slides behind a panel, in one of its free corners."""
    y, va = (0.05, 'bottom') if corner == 'lower right' else (0.95, 'top')
    ax.text(0.97, y, f'{n} slides', transform=ax.transAxes, ha='right', va=va, fontsize=8,
            color='#555555')


def auroc_panel(ax, group, tables, report):
    """AUROC of one lesion group against the negatives, for every curve and the full bag."""
    name = GROUPS[group]
    full = tables[FULL_BAG[0]]
    every_tile = full[(full.strategy == FULL_BAG[1]) & (full.group == group) & (full.k == 0)]
    value = float(every_tile.auroc.iloc[0])
    spec = style.METHODS['full']
    ax.axhline(value, color=spec['color'], ls=spec['ls'], lw=1.0, label=spec['label'], zorder=1)
    report.append((name, spec['label'], 'all', value))
    for run, strategy, spec in AUROC_CURVES:
        if tables[run] is None:
            report.append((name, spec['label'], 'missing', float('nan')))
            continue
        c = group_curve(tables[run], strategy, group)
        ax.plot(c.k, c.auroc, zorder=3 if spec is IXTLI_1024 else 2,
                markevery=style.marked(c.k, LABELED), **spec)
        for k in REPORT_AT:
            report.append((name, spec['label'], k, at(c, k, 'auroc')))
    count(ax, int(every_tile.lesions.iloc[0]), 'lower right')
    budget_axis(ax)
    ax.set_ylim(0.45, 1.01)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_title(name)
    ax.grid(axis='y', color='#e5e5e5', lw=0.5)
    ax.set_axisbelow(True)


def localisation_panel(ax, local, report):
    """Fraction of the chosen tiles inside the annotated lesions, per strategy and budget."""
    chance = float(local.chance.iloc[0])
    ax.axhline(chance, lw=1.0, zorder=1, **CHANCE)
    report.append(('Localization', CHANCE['label'], 'all', chance))
    for strategy, spec in LOCALIZATION:
        c = local[local.strategy == strategy].sort_values('k')
        ax.plot(c.k, c.precision, zorder=3 if spec is IXTLI_1024_T1 else 2, **spec)
        for k in REPORT_AT:
            report.append(('Localization', spec['label'], k, at(c, k, 'precision')))
    budgets = sorted(int(k) for k in local.k.unique())
    ax.set_xscale('log', base=2)
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    ax.minorticks_off()
    ax.set_xlim(budgets[0] / 1.5, budgets[-1] * 1.5)
    ax.set_yscale('log')
    ax.set_ylim(0.01, 1.1)
    ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1])
    ax.set_yticklabels(['0.01', '0.03', '0.1', '0.3', '1'])
    ax.set_xlabel('Tiles classified per slide')
    ax.set_ylabel('Chosen tiles\ninside the lesion')
    ax.set_title('Tile localization')
    count(ax, int(local.slides.iloc[0]), 'upper right')
    ax.grid(axis='y', color='#e5e5e5', lw=0.5)
    ax.set_axisbelow(True)


def legend_below(fig, axes):
    handles = {}
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    labels = [s['label'] for s in LEGEND if s['label'] in handles]
    style.legend_under(fig, axes, [handles[l] for l in labels], labels, ncol=4, handlelength=2.2,
                       columnspacing=1.4, handletextpad=0.5)


def main():
    style.setup()
    tables = {run: lesion_size(run) for run, _, _ in AUROC_CURVES}
    local = pd.read_csv(os.path.join(style.ROOT, COHORT, 'ixtli_seed32', 'localisation',
                                     'summary.csv'))
    local = local[local.stage == 'all']

    fig = plt.figure(figsize=(style.DOUBLE, 1.65))
    outer = fig.add_gridspec(1, 2, width_ratios=[3, 1.1], wspace=0.28, left=0.085, right=0.995,
                             top=0.9, bottom=0.37)
    inner = outer[0].subgridspec(1, 3, wspace=0.12)
    axes = [fig.add_subplot(inner[0])]
    axes += [fig.add_subplot(inner[i], sharey=axes[0]) for i in (1, 2)]
    ax_local = fig.add_subplot(outer[1])

    report = []
    for ax, group in zip(axes, GROUPS):
        auroc_panel(ax, group, tables, report)
    axes[0].set_ylabel('AUROC against\nnegative slides')
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    # The three panels share the budget axis: one label, under the middle panel.
    for ax in (axes[0], axes[2]):
        ax.set_xlabel('')
    localisation_panel(ax_local, local, report)
    legend_below(fig, axes + [ax_local])

    print(f'{"panel":22s} {"curve":34s} {"k":>7s} {"value":>7s}')
    for panel, label, k, value in report:
        print(f'{panel:22s} {label:34s} {str(k):>7s} {value:7.3f}')
    style.save(fig, 'camelyon17')


if __name__ == '__main__':
    main()
