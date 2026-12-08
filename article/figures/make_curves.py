"""Test AUROC against the number of tiles classified per slide.

``curves.pdf`` is TCGA-BRCA ER alone, for the main text, and ``curves_more.pdf`` has one panel
for each of the other main cohorts (UBC-OCEAN and TCGA-RCC, ``style.ORDER``), side by side,
for the supplement.
Each panel plots the mean test AUROC over the ten folds at every budget from 4 to 4096 tiles
and with every tile ("all"): ixtli (weighted sampling with its U-Net, T = 0.5; the band is
the mean +/- one standard deviation over the folds) and the full-bag ABMIL model fed with
random tiles, a regular grid, tiles drawn by hematoxylin density and the k tiles of highest
attention of its own full-bag pass (the oracle attention top-k), ADMIL, our implementation from
its paper, on the cohorts where it ran, and EAGLE, with its 25 tiles among the budgets. The dashed line is the full bag
(ABMIL on every tile).
Attention sampling is the curve of its model trained at 64 tiles, evaluated at every budget
(``ats/evaluation_trained_k64``). ZoomMIL at 16, 64 and 256 tiles at 20x (its runs with k = 4
and k = 16, and the run with k = 16 zoomed into 64 tiles per level at test,
``style.ZOOMMIL_DEPLOY``) and HDMIL (at the mean number of tiles per slide that its threshold keeps) are single
points; the standard deviation over the folds is printed. A reference line that falls below the panel is named
with its value inside the panel.

``curves_camelyon.pdf`` repeats the figure for CAMELYON17 with ixtli at both thumbnail sizes
(1024 px at T = 0.5, the default, and at T = 1; 2048 px at T = 1, to be read against 1024 px at
the same T), random tiles, the oracle attention top-k and the full bag.

Every number is the per-fold test AUROC in
``<IXTLI_OUTPUT>/<cohort>/<run>/evaluation/fold_{0..9}_metrics.csv`` (itself the mean over
30 draws for the stochastic strategies), averaged over the folds. The runs and strategies
behind the curves are ``style.CURVES``; ZoomMIL the runs ``zoommil_k16`` and ``zoommil_k4`` and HDMIL the ``hdmil_threshold`` row of the
run ``hdmil``. The script prints the AUROC of every curve at 64 and 4 tiles and with every tile,
and the value of every line and point.
"""
import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba

import style

# Budgets whose tick label is written (every budget keeps its tick): every other one in the
# single-column figure, every fourth one in a quarter of a double column.
LABELLED_SINGLE = {4, 16, 64, 256, 1024, 4096}
LABELLED_QUARTER = {4, 16, 64, 256}
BAND_ALPHA = 0.2
IXTLI_2048 = dict(label='Ixtli, 2048 px (T = 1)', color=style.IXTLI_LIGHT, marker='o', ls='-')
IXTLI_1024_T1 = dict(label='Ixtli, 1024 px (T = 1)', color=style.IXTLI_LIGHT, marker='o', ls=(0, (3, 1.5)))
# Legend of curves.pdf, read column by column: the curves fill the first row, the reference
# lines and the single points the second.
LEGEND_MAIN = ['ixtli', 'full', 'random', 'grid', 'zoommil', 'hema', 'hdmil', 'oracle', 'ats', 'admil', 'eagle']


def series(cohort, run, strategy, evaluation='evaluation'):
    """Mean and std of the AUROC over the folds at every budget, with the axis position ``x``.

    ``draw_std`` is the standard deviation of the AUROC over the 30 draws of a stochastic
    strategy, averaged over the folds (zero for a deterministic one): the uncertainty of one
    evaluation, which the band of a curve shows. Returns ``None`` when the run has no complete
    evaluation or lacks the strategy.
    """
    df = style.metrics(cohort, run, evaluation)
    if df.empty or strategy not in set(df.strategy):
        return None
    c = style.curve(df, strategy)
    rows = df[df.strategy == strategy]
    c['draw_std'] = c.k.map(rows.groupby('k').auroc_std.mean()).fillna(0.0)
    c['x'] = c.k.map(style.x_of)
    return c.sort_values('x').reset_index(drop=True)


def at(c, k):
    """Mean AUROC of a series at budget ``k`` (0 for every tile), ``nan`` when absent."""
    row = c[c.k == k]
    return float(row['mean'].iloc[0]) if len(row) else float('nan')


def every_tile(cohort, run, strategy):
    """Mean and std over the folds of a method evaluated with every tile (``k = 0``)."""
    c = series(cohort, run, strategy)
    if c is None or not (c.k == 0).any():
        return None
    row = c[c.k == 0].iloc[0]
    return float(row['mean']), float(row['std'])


def single_point(cohort, run, strategy, k=None, evaluation='evaluation'):
    """Tiles, mean and std over the folds of a method evaluated at a single budget (``k``, or
    the one row per fold when None).

    The number of tiles is the mean per slide over the cohort (the ``k`` of each fold weighted
    by its slides), which differs between folds for HDMIL.
    """
    df = style.metrics(cohort, run, evaluation)
    if df.empty or strategy not in set(df.strategy):
        return None
    rows = df[df.strategy == strategy]
    if k is not None:
        rows = rows[rows.k == k]
        if rows.empty:
            return None
    tiles = float(np.average(rows.k, weights=rows.slides))
    return tiles, float(rows.auroc.mean()), float(rows.auroc.std(ddof=1))


LW = 0.9                                               # thin enough to tell the curves apart


def y_limits(low_at_4, high):
    """From 0.02 below the lowest curve at k = 4 to 0.01 above the highest value, on a 0.02 grid.

    The upper limit stays at 1, the largest AUROC.
    """
    lo = math.floor((low_at_4 - 0.02) / 0.02 + 1e-9) * 0.02
    hi = min(1.0, math.ceil((high + 0.01) / 0.02 - 1e-9) * 0.02)
    return lo, hi


class Panel:
    """One axis, the extremes of what it holds (for the y limits) and the values it prints."""

    def __init__(self, ax, cohort, labeled):
        self.ax, self.cohort, self.labeled = ax, cohort, set(labeled)
        self.low_at_4, self.high = 1.0, 0.0
        self.lines = []                                # (label, value, colour) of the references
        self.printed = []

    def curve(self, run, strategy, spec, band=False, evaluation='evaluation', **kw):
        """A curve through every budget and the every-tile point, with markers on the labeled
        budgets and every tile; the band is +/- one standard deviation over the draws, averaged
        over the folds, where the strategy draws."""
        c = series(self.cohort, run, strategy, evaluation)
        if c is None:
            self.printed.append(f'{self.cohort}: {run}/{strategy} missing')
            return
        kw = {'lw': LW, 'markersize': 2.0, **kw}
        self.ax.plot(c.x, c['mean'], color=spec['color'], marker=spec['marker'], ls=spec['ls'],
                     label=spec['label'], markevery=style.marked(c.k, self.labeled), **kw)
        if band and (c.draw_std > 0).any():
            self.ax.fill_between(c.x, c['mean'] - c.draw_std, c['mean'] + c.draw_std,
                                 color=spec['color'], alpha=BAND_ALPHA, lw=0)
        self.low_at_4 = min(self.low_at_4, at(c, 4))
        self.high = max(self.high, float(c['mean'].max()))
        self.printed.append(f'{self.cohort} {spec["label"]}: AUROC at k = 64 {at(c, 64):.3f}, '
                            f'at k = 4 {at(c, 4):.3f}, every tile {at(c, 0):.3f}')

    def line(self, value, spec, ls):
        """A horizontal reference: a method evaluated with every tile."""
        mean, std = value
        self.ax.axhline(mean, color=spec['color'], ls=ls, lw=0.8, label=spec['label'], zorder=1)
        self.lines.append((spec['label'], mean, spec['color']))
        self.high = max(self.high, mean)
        self.printed.append(f'{self.cohort} {spec["label"]}, every tile: {mean:.3f} +/- {std:.3f}')

    def point(self, x, mean, std, spec, label=None, ms=3.6, note=''):
        """A method evaluated at one budget, as a single point; ``std`` over the folds is only
        printed."""
        self.ax.plot([x], [mean], color=spec['color'], marker=spec['marker'], ls='none', ms=ms,
                     label=label or spec['label'], zorder=4)
        self.high = max(self.high, mean)
        self.printed.append(f'{self.cohort} {spec["label"]}{note}: {mean:.3f} +/- {std:.3f}')

    def finish(self, title):
        """Axes, limits, grid and the note for a reference line that falls below the panel."""
        ax = self.ax
        lo, hi = y_limits(self.low_at_4, self.high)
        style.budget_axis(ax, every_tile=True, labeled=self.labeled)
        ax.set_xlim(4 / 1.4, style.x_of(0) * 1.4)
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(plt.MultipleLocator(0.04 if hi - lo > 0.12 else 0.02))
        ax.grid(axis='y', color='#e5e5e5', lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title)
        below = [(label, value, colour) for label, value, colour in self.lines if value < lo]
        for i, (label, value, colour) in enumerate(below):
            ax.text(0.97, 0.03 + 0.2 * i, f'{label}: {value:.2f}\n(below the axis)',
                    transform=ax.transAxes, fontsize=7, color=colour, ha='right', va='bottom',
                    linespacing=1.1)


def legend_below(fig, axes, order, ncol):
    """One legend for the figure, under the panels, with the entries in ``order``."""
    handles = {}
    for ax in np.atleast_1d(axes):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    labels = [style.METHODS[k]['label'] if k in style.METHODS else k for k in order]
    labels = [l for l in labels if l in handles]
    style.legend_under(fig, axes, [handles[l] for l in labels], labels, ncol=ncol, handlelength=2.2,
                       columnspacing=1.3, handletextpad=0.5)


def main_panel(ax, cohort):
    """One cohort of ``curves.pdf``; returns the printed values."""
    p = Panel(ax, cohort, LABELLED_QUARTER)
    for key, (run, strategy) in style.CURVES.items():
        p.curve(run, strategy, style.METHODS[key], band=(key == 'ixtli'))
    p.line(style.full_bag(cohort), style.METHODS['full'], ls='--')
    zoom = style.ZOOMMIL_DEPLOY
    for run, x, evaluation, k in [('zoommil_k4', 16, 'evaluation', None), ('zoommil_k16', 64, 'evaluation', None),
                                  (zoom['run'], zoom['k'], zoom['evaluation'], zoom['k'])]:
        point = single_point(cohort, run, 'zoommil', k=k, evaluation=evaluation)
        if point is None:
            p.printed.append(f'{cohort}: {run} {evaluation} missing')
            continue
        label = style.METHODS['zoommil']['label'] if x == 64 else '_nolegend_'
        p.point(x, point[1], point[2], style.METHODS['zoommil'], label=label, ms=3.2,
                note=f' ({run}, {evaluation}, {x} tiles)')
    # attention sampling: its model trained at 64 tiles, evaluated at every budget
    p.curve('ats', 'ats', style.METHODS['ats'], evaluation='evaluation_trained_k64')
    point = single_point(cohort, 'hdmil', 'hdmil_threshold')
    if point is None:
        p.printed.append(f'{cohort}: hdmil missing')
    else:
        p.point(point[0], point[1], point[2], style.METHODS['hdmil'], ms=4.6,
                note=f' (threshold, {point[0]:,.0f} tiles per slide on average)')
    p.finish(style.COHORTS[cohort])
    return p.printed


def make_main():
    """TCGA-BRCA ER alone, one column wide, for the main text."""
    fig, ax = plt.subplots(figsize=(style.SINGLE, 2.75))
    printed = main_panel(ax, 'tcga_brca_er')
    ax.set_ylabel('Test AUROC')
    fig.subplots_adjust(left=0.14, right=0.98, top=0.92, bottom=0.40)
    legend_below(fig, ax, LEGEND_MAIN, ncol=3)
    style.save(fig, 'curves')
    return printed


def make_more():
    """The other main cohorts, two panels a row, for the supplement."""
    cohorts = [c for c in style.ORDER if c not in ('tcga_brca_er', 'camelyon17')]
    rows = (len(cohorts) + 1) // 2
    fig, grid = plt.subplots(rows, 2, figsize=(style.DOUBLE * 0.8, 1.95 * rows + 0.3), squeeze=False)
    axes = grid.ravel()
    for ax in axes[len(cohorts):]:
        ax.set_visible(False)
    printed = []
    for ax, cohort in zip(axes, cohorts):
        printed += main_panel(ax, cohort)
    for ax in grid[:, 0]:
        ax.set_ylabel('Test AUROC')
    for ax in grid[:-1].ravel():
        ax.set_xlabel('')                               # the lower row names the axis
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.25 if rows > 1 else 0.42,
                        wspace=0.22, hspace=0.35)
    legend_below(fig, [ax for ax in axes[-2:] if ax.get_visible()], LEGEND_MAIN, ncol=4)
    style.save(fig, 'curves_more')
    return printed


def make_camelyon():
    cohort = 'camelyon17'
    fig, ax = plt.subplots(figsize=(style.SINGLE, 2.7))
    p = Panel(ax, cohort, LABELLED_SINGLE)
    p.curve('ixtli_temp05_seed32', 'selector_sample',
            dict(style.METHODS['ixtli'], label='ixtli, 1024 px (T = 0.5)'), band=True)
    p.curve('ixtli_seed32', 'selector_sample', IXTLI_1024_T1, markersize=2.3)
    p.curve('ixtli_thumb2048_seed32', 'selector_sample', IXTLI_2048, markerfacecolor='white',
            markeredgewidth=0.9)
    p.curve(*style.CURVES['random'], style.METHODS['random'])
    p.curve(*style.CURVES['oracle'], style.METHODS['oracle'])
    p.line(style.full_bag(cohort), style.METHODS['full'], ls='--')
    p.finish(style.COHORTS[cohort])
    ax.set_ylabel('Test AUROC')
    fig.subplots_adjust(left=0.14, right=0.98, top=0.91, bottom=0.34)
    # Two columns of three rows: the ixtli runs, then random tiles and the two references.
    legend_below(fig, ax, ['Ixtli, 1024 px (T = 0.5)', IXTLI_1024_T1['label'], IXTLI_2048['label'],
                           'random', 'oracle', 'full'], ncol=2)
    style.save(fig, 'curves_camelyon')
    return p.printed


if __name__ == '__main__':
    style.setup()
    for line in make_main() + make_more() + make_camelyon():
        print(line)
