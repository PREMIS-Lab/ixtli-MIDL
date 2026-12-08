"""Inference cost of every method: wall-clock per slide against slide size, and its stages.

Left panel: the wall-clock seconds of the inference of one slide, from the slide file to the
prediction on one GPU, against the number of 20x tissue tiles of the slide, for 30 test
slides of fold 0 of TCGA-BRCA ER (filled markers) and 30 of CAMELYON17 (hollow markers), one
marker per method. The thin line of each method is the least-squares fit of log seconds on
log tiles over both cohorts; its slope, the exponent of the power law written in the legend,
says how the cost grows with the size of the slide (1 is proportional, 0 is constant).

Right panel: the median seconds of each stage of the inference on TCGA-BRCA ER, stacked, one
bar per method, with the median total written at the end of the bar; the row below draws the
same bars for TCGA-RCC and CAMELYON17 (a method not timed on a cohort has no bar). The stages 'open',
'thumbnail', '1.25x view', 'selector' and 'aggregator' are drawn only when their median is at
least 3 percent of the median total of the method; 'other' gathers the rest, together with
the time that no stage clock covers, so that each bar ends at its median total.

The numbers come from ``<root>/cost/time_<cohort>.csv`` of the three cohorts,
written by ``scripts/cost_time.py`` (one A100, two reading processes, the slide file dropped
from the page cache before each method; the rows with device cuda). The fitted slopes and
the medians drawn are printed.
"""
import os

import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, NullFormatter

import style

# Method in the timing tables, key of style.METHODS and label, in the order of the bars.
METHODS = [
    ('every tile',     'full',      'Full bag (ABMIL)'),
    (f'ADMIL k = {style.DEPLOY}',   'admil',     f'ADMIL (k = {style.DEPLOY})'),
    (f'EAGLE k = {style.DEPLOY}',   'eagle',     f'EAGLE (k = {style.DEPLOY})'),
    ('HDMIL',          'hdmil',     'HDMIL'),
    (style.ZOOMMIL_DEPLOY['time'], 'zoommil',   'ZoomMIL'),
    (f'attention sampling k = {style.DEPLOY}', 'ats', f'Attention sampling (k = {style.DEPLOY})'),
    (f'ixtli k = {style.DEPLOY}',   'ixtli',     f'Ixtli (k = {style.DEPLOY})'),
    ('ixtli k = 4',    'ixtli',     'Ixtli (k = 4)'),
    ('thumbnail CNN',  'thumbnail', 'Thumbnail CNN'),
]
KEY = {m: k for m, k, _ in METHODS}
LABEL = {m: lab for m, _, lab in METHODS}
SCATTER = ['every tile', f'ADMIL k = {style.DEPLOY}', f'EAGLE k = {style.DEPLOY}', 'HDMIL', style.ZOOMMIL_DEPLOY['time'],
           f'attention sampling k = {style.DEPLOY}', f'ixtli k = {style.DEPLOY}', 'ixtli k = 4']
MARKER_SIZE = {'o': 3.6, 's': 3.2, 'X': 4.2, '*': 5.8, 'h': 4.4, 'p': 4.0, 'd': 4.0}   # visually equal areas
COHORTS = [('tcga_brca_er', 'TCGA-BRCA ER', True), ('camelyon17', 'CAMELYON17', False)]   # filled?

# Stages in the order they are stacked, with their label and colour; 'other' closes the bar.
STAGES = {
    'open':       ('Open slide',          '#d9d9d9'),
    'thumbnail':  ('Thumbnail (1024 px)', style.PASTEL[1]),
    'low_res':    ('1.25× view',          style.PASTEL[2]),
    'selector':   ('Selector',            style.PASTEL[4]),
    'tile_read':  ('Tile reading',        style.PASTEL[0]),
    'encoder':    ('Encoder (CONCH)',     '#34558b'),
    'aggregator': ('Aggregator',          style.PASTEL[9]),
    'other':      ('Other',               '#bfbfbf'),
}
CLOCKS = [s for s in STAGES if s != 'other']
SMALL = ['open', 'thumbnail', 'low_res', 'selector', 'aggregator']
SMALL_SHARE = 0.03                                  # under this share of the total, a small stage goes to 'other'
BAR_COHORT = 'tcga_brca_er'
BAR_COHORTS = ['tcga_brca_er', 'tcga_rcc', 'camelyon17']


def colour(method):
    """Colour of a method; ixtli with k = 4 takes a lighter tint of ixtli's red."""
    c = np.array(matplotlib.colors.to_rgb(style.METHODS[KEY[method]]['color']))
    if method == 'ixtli k = 4':
        c = 1 - 0.5 * (1 - c)
    return tuple(c)


def timing():
    """The per-slide timings of the four cohorts on the GPU."""
    # the methods that do not depend on the budget from the first timing, the others from the
    # timing at the deployment budget
    parts = [style.cost(f'time_{c}') for c in BAR_COHORTS]
    parts += [pd.read_csv(f) for f in (os.path.join(style.ROOT, 'cost', f'time_{c}_deploy{style.DEPLOY}.csv')
                                         for c in BAR_COHORTS) if os.path.exists(f)]
    t = pd.concat(parts, ignore_index=True)
    return t[t.device == 'cuda'].copy()


def power_law(x, y):
    """Least-squares fit of log10 y on log10 x: intercept and slope."""
    slope, intercept = np.polyfit(np.log10(x), np.log10(y), 1)
    return intercept, slope


def scatter_panel(ax, t):
    """Seconds per slide against tiles in the slide, with the fitted power law of each method."""
    slopes, handles = {}, []
    t = t[t.cohort.isin([c for c, _, _ in COHORTS])]
    for method in SCATTER:
        d = t[t.method == method]
        marker = style.METHODS[KEY[method]]['marker']
        c = colour(method)
        x, y = d.n_tiles_20x.values.astype(float), d.total_s.values
        intercept, slope = power_law(x, y)
        slopes[method] = slope
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, 10 ** (intercept + slope * np.log10(xs)), color=c, lw=0.7, alpha=0.85, zorder=2)
        for cohort, _, filled in COHORTS:
            dc = d[d.cohort == cohort]
            ax.plot(dc.n_tiles_20x, dc.total_s, ls='none', marker=marker, ms=MARKER_SIZE[marker],
                    color=c, mfc=c if filled else 'none', mew=0.7, alpha=0.9, zorder=3)
        handles.append(Line2D([], [], marker=marker, ms=MARKER_SIZE[marker], color=c, lw=0.7,
                              label=f'{LABEL[method]}, $\\propto n^{{{slope:.2f}}}$'))
    for _, name, filled in COHORTS:
        handles.append(Line2D([], [], ls='none', marker='o', ms=3.6, color='#555555',
                              mfc='#555555' if filled else 'none', mew=0.7,
                              label=f'{"Filled" if filled else "Hollow"}: {name}'))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks([1000, 3000, 10000, 30000])
    ax.set_xticklabels(['1,000', '3,000', '10,000', '30,000'])
    ax.set_yticks([1, 10, 100])
    ax.set_yticklabels(['1', '10', '100'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel('Tissue tiles in the slide ($n$, 20×)')
    ax.set_ylabel('Seconds per slide (one GPU)')
    ax.grid(axis='y', color='#e5e5e5', lw=0.5, zorder=0)
    return slopes, handles


def stage_medians(t, cohort=BAR_COHORT):
    """Median seconds per stage and method on one cohort, with the median total of each.

    A small stage under ``SMALL_SHARE`` of the median total goes to 'other', which also takes
    the difference between the median total and the stage medians drawn.
    """
    d = t[t.cohort == cohort]
    rows, totals = {}, {}
    for method, _, _ in METHODS:
        m = d[d.method == method]
        if not len(m):
            continue
        total = float(m.total_s.median())
        med = {s: float(m[f'{s}_s'].median()) for s in CLOCKS}
        for s in SMALL:
            if med[s] < SMALL_SHARE * total:
                med.pop(s)
        med['other'] = max(total - sum(med.values()), 0.0)
        rows[method], totals[method] = med, total
    return rows, totals


def stage_panel(ax, rows, totals, cohort=BAR_COHORT, labels=True, legend=True, xlabel=True):
    """Stacked horizontal bars of the stage medians, one bar per method, top to bottom."""
    order = [m for m, _, _ in METHODS]
    y = np.arange(len(order))[::-1]
    used = [s for s in STAGES if any(rows[m].get(s, 0.0) > 0 for m in order if m in rows)]
    xmax = max(totals.values())
    for i, method in enumerate(order):
        if method not in rows:
            continue
        left = 0.0
        for s in used:
            w = rows[method].get(s, 0.0)
            if w > 0:
                ax.barh(y[i], w, left=left, height=0.62, color=STAGES[s][1], edgecolor='white',
                        lw=0.3, zorder=2)
                left += w
        total = totals[method]
        ax.text(left + 0.012 * xmax, y[i], f'{total:.1f} s' if total < 10 else f'{total:.0f} s',
                va='center', ha='left', fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[m] for m in order] if labels else [])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, xmax * 1.22)
    ax.xaxis.set_major_locator(MultipleLocator(50 if xmax > 120 else 20))
    if xlabel:
        ax.set_xlabel(f'Median seconds per slide ({style.COHORTS[cohort]})')
    else:
        ax.set_title(style.COHORTS[cohort], fontsize=8, pad=2)
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    ax.grid(axis='x', color='#e5e5e5', lw=0.5, zorder=0)
    if not legend:
        return
    handles = [Patch(facecolor=STAGES[s][1], label=STAGES[s][0]) for s in used]
    ax.legend(handles=handles, loc='lower right', bbox_to_anchor=(1.0, 0.0), ncol=1,
              handlelength=1.0, handleheight=0.8, handletextpad=0.4, borderaxespad=0.1,
              labelspacing=0.3, fontsize=7.5)


def main():
    style.setup()
    t = timing()
    fig = plt.figure(figsize=(style.DOUBLE, 4.4))
    upper, lower = fig.subfigures(2, 1, height_ratios=[2.6, 1.8])
    ax1, ax2 = upper.subplots(1, 2, gridspec_kw=dict(width_ratios=[1.0, 1.15], wspace=0.66))
    slopes, handles = scatter_panel(ax1, t)
    rows, totals = stage_medians(t)
    stage_panel(ax2, rows, totals)
    upper.legend(handles=handles, loc='lower center', ncol=4, bbox_to_anchor=(0.5, -0.005),
                 columnspacing=1.2, handlelength=1.8, handletextpad=0.5, fontsize=7.5)
    upper.subplots_adjust(left=0.065, right=0.995, top=0.975, bottom=0.37)
    others = {}
    for ax, cohort in zip(lower.subplots(1, len(BAR_COHORTS) - 1, gridspec_kw=dict(wspace=0.08)), BAR_COHORTS[1:]):
        r, tot = stage_medians(t, cohort)
        stage_panel(ax, r, tot, cohort, labels=cohort == BAR_COHORTS[1], legend=False, xlabel=False)
        others[cohort] = (r, tot)
    lower.supxlabel('Median seconds per slide', fontsize=9, y=0.02)
    lower.subplots_adjust(left=0.155, right=0.995, top=0.90, bottom=0.25)
    style.save(fig, 'cost')

    n = {c: int((t[t.cohort == c].method == 'every tile').sum()) for c, _, _ in COHORTS}
    print(f'Slope of log seconds on log tiles (GPU; slides {n}):')
    for m, b in slopes.items():
        print(f'  {m:16s} {b:6.3f}')
    for cohort, (r, tot) in [(BAR_COHORT, (rows, totals))] + list(others.items()):
        print(f'Median seconds per stage on {style.COHORTS[cohort]} (GPU), small stages in other:')
        for m, _, _ in METHODS:
            if m in r:
                parts = '  '.join(f'{s} {v:.3f}' for s, v in r[m].items() if v > 0)
                print(f'  {m:16s} total {tot[m]:8.3f}  {parts}')


if __name__ == '__main__':
    main()
