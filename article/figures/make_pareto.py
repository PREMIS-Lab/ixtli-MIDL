"""Test AUROC against the inference cost per slide of every method.

Three figures of the supplement, one panel per cohort; ``pareto.pdf`` of the main text, with a curve
for every method that has a tile budget, is drawn by ``make_pareto_curves.py``.
``pareto_flops.pdf`` (UBC-OCEAN and TCGA-RCC, the cohorts not in ``pareto.pdf``) places each method by its
compute per slide in TFLOPs, from ``<root>/cost/<style.FLOPS>.csv`` (``gflops_mean`` / 1000,
written by ``scripts/cost_flops.py``), on a log axis, with the Pareto front, the points that no
other point beats in both lower compute and higher AUROC, and the region it dominates (costlier
and lower than a point of the front) shaded; the full bag's AUROC is a dashed line, the arrow
along it the ratio of the full bag's compute to ixtli's, and the competitors are named in the
legend. The thumbnail CNN and the other six full-bag heads are left out of it.
``pareto_time.pdf`` (TCGA-BRCA ER and CAMELYON17) and ``pareto_more.pdf`` (TCGA-RCC) place each method by the median wall-clock seconds per slide on one A100, from
``<root>/cost/<style.TIME_SUMMARY>.csv`` (device cuda, 30 test slides of fold 0 per cohort,
written by ``scripts/cost_time.py``), with the other six full-bag heads as small grey squares at
the cost of the full bag and the thumbnail CNN; they are drawn once that timing exists.

Ixtli is drawn at every budget of ``BUDGETS``, 4 to 4096 tiles, joined, with a larger marker at
the deployment budget ``style.DEPLOY``; every other method is one point, at the deployment budget
when it has one. The AUROC of each point is the
mean over the ten folds of ``<root>/<cohort>/<run>/evaluation/fold_{0..9}_metrics.csv``: ixtli
(``ixtli_temp05_seed32``, weighted sampling), random tiles (``abmil_nodropout``), the full bag of
ABMIL (``abmil_nodropout``, every tile), ZoomMIL trained with k = 16 and zooming into a quarter of the budget per
level (``style.ZOOMMIL_DEPLOY``), HDMIL at its own threshold (the one row per fold, whatever the
number of tiles it keeps), ADMIL (run ``admil``), EAGLE (run ``eagle``), attention sampling (its model trained at 64
tiles, ``ats/evaluation_trained_k64``) and the thumbnail CNN; a point whose run or cost is
missing is left out. On the time axis the thumbnail CNN lies far below every other method, so
the y axis starts above it and its marker sits on the lower edge with its AUROC written next to
it. A thin arrow between the full bag and ixtli carries the ratio of their costs where the two
are within 0.01 AUROC.

Every (x, y) pair drawn is printed, so that the figure can be checked against the tables.
"""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import style

COHORTS = ['tcga_brca_er', 'camelyon17']           # the wall-clock figure
MORE_COHORTS = ['tcga_rcc']                         # its counterpart in the supplement
FLOPS_COHORTS = list(style.COHORTS)                 # the accuracy-compute figure, every cohort
HEIGHT = 1.55

# One entry per point: its method in style.METHODS, its row in cost/time_summary.csv and in
# cost/<cohort>_flops.csv, and the evaluation behind its AUROC as (cohort suffix, run,
# strategy, budget); budget None takes the one row per fold whatever its k, as for HDMIL.
D = style.DEPLOY                                    # the deployment budget of the main comparison
ZOOM = style.ZOOMMIL_DEPLOY


BUDGETS = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)     # of ixtli's curve


def _budget(method, k, curve):
    """Ixtli or random tiles at one budget; ``curve`` makes it a point of the method's curve."""
    names = {'ixtli': ('ixtli k = {}', 'ixtli, k = {}'), 'random': ('random k = {}', 'random or grid, k = {}')}
    time, flops = (n.format(k) for n in names[method])
    return dict(key=f'{method}{k}', method=method, curve=curve, time=time, flops=flops,
                auroc=('', *style.CURVES[method], k))


POINTS = [
    *[_budget('ixtli', k, curve=True) for k in BUDGETS],
    _budget('random', D, curve=False),
    dict(key='full',      method='full',      time='every tile',     flops='every tile, ABMIL gated',
         auroc=('', 'abmil_nodropout', 'random', 0)),
    dict(key='zoommil',   method='zoommil',   time=ZOOM['time'], flops=ZOOM['flops'],
         auroc=('', ZOOM['run'], 'zoommil', ZOOM['k'], ZOOM['evaluation'])),
    dict(key='hdmil',     method='hdmil',     time='HDMIL',          flops='HDMIL (its threshold)',
         auroc=('', 'hdmil', 'hdmil_threshold', None)),
    dict(key='thumbnail', method='thumbnail', time='thumbnail CNN',  flops='thumbnail CNN',
         auroc=('', 'thumbnail', 'thumbnail', 0)),
    dict(key='admil',     method='admil',     time=f'ADMIL k = {D}',   flops=f'ADMIL, k = {D}',
         auroc=('', 'admil', 'admil', D)),
    dict(key='eagle',     method='eagle',     time=f'EAGLE k = {D}',   flops=f'EAGLE, k = {D}',
         auroc=('', 'eagle', 'eagle', D)),
    dict(key='ats',       method='ats',       time=f'attention sampling k = {D}', flops=f'attention sampling, k = {D}',
         auroc=('', 'ats', 'ats', D, 'evaluation_trained_k64')),
]
DEPLOY_KEY = f'ixtli{D}'
DEPLOY_KEYS = (DEPLOY_KEY,)                         # the point of the curve drawn as a method's marker
# The curve of ixtli over its budgets (Fig. 3 gives the curves of the other selections).
CURVE_STYLE = {'ixtli': dict(color=style.METHODS['ixtli']['color'], lw=1.1, ms=2.4, zorder=4)}
OTHER_HEADS = dict(label='Other full-bag models', color='#a6a6a6', marker='s', markersize=2.6)
MARKER_SIZE = {'ixtli': 4.5, 'full': 4.5, 'random': 4.5, 'zoommil': 4.5, 'hdmil': 6.5,
               'thumbnail': 4.5, 'admil': 4.5, 'eagle': 4.8, 'ats': 5.0}
LEGEND_LABELS = {}
# Legend entries in the order they are read, two rows of five: matplotlib fills a legend
# column by column, so consecutive pairs share a column.
LEGEND_ORDER = ['ixtli', 'random', 'full', 'other', 'zoommil', 'hdmil', 'thumbnail', 'admil', 'eagle', 'ats']

AXES = {
    'time':  dict(name='pareto', xlabel='Median wall-clock seconds per slide (GPU)', unit='s'),
    'time_more': dict(name='pareto_more', xlabel='Median wall-clock seconds per slide (GPU)', unit='s'),
    'flops': dict(name='pareto_flops', xlabel='Compute per slide (TFLOPs)', unit='TFLOPs'),
}


def auroc(cohort, run, strategy, k=None, evaluation='evaluation'):
    """Mean over the ten folds of the AUROC of one strategy at one budget (None: any k); None
    when the run has no complete evaluation or no row of the strategy."""
    df = style.metrics(cohort, run, evaluation)
    if df.empty:
        return None
    rows = df[df.strategy == strategy]
    if k is not None:
        rows = rows[rows.k == k]
    if len(rows) == 0:
        return None
    if len(rows) != 10:
        raise ValueError(f'{cohort}/{run} {strategy} k={k}: {len(rows)} rows, expected 10')
    return float(rows.auroc.mean())


def aurocs(cohort):
    """AUROC of every point and, separately, of the other six full-bag heads."""
    y = {p['key']: auroc(cohort + p['auroc'][0], *p['auroc'][1:]) for p in POINTS}
    heads = {label: style.full_bag(cohort, run)[0] for run, label in style.HEADS.items()
             if run != 'abmil_nodropout' and not style.metrics(cohort, run).empty}
    return y, heads


def costs(cohort, axis):
    """Cost of every point on one axis: seconds per slide (time) or TFLOPs per slide (flops)."""
    if axis == 'time':
        # ixtli between 4 tiles and the deployment budget was timed in the first run only
        t = pd.concat([style.cost(style.TIME_SUMMARY), style.cost('time_summary')]).drop_duplicates(
            ['cohort', 'device', 'method'])
        t = t[(t.cohort == cohort) & (t.device == 'cuda')].set_index('method')
        return {p['key']: float(t.loc[p['time'], 'total_s_median']) if p['time'] in t.index else None
                for p in POINTS}
    f = style.cost(style.FLOPS.format(cohort=cohort)).set_index('method')
    return {p['key']: float(f.loc[p['flops'], 'gflops_mean']) / 1000 if p['flops'] in f.index else None
            for p in POINTS}


def y_limits(y, heads):
    """From 0.01 below the lowest point on the axis to a 0.02 grid above the arrow."""
    on_axis = [v for k, v in y.items() if k != 'thumbnail' and v is not None]
    lo = math.floor((min(on_axis) - 0.01) / 0.02) * 0.02
    y_arrow = max(y['full'], y[DEPLOY_KEY], *heads.values()) + 0.012
    hi = min(math.ceil((y_arrow + 0.02) / 0.02) * 0.02, 1.015)     # an AUROC ends at 1
    return lo, hi, y_arrow


TRADEOFF_SIZE = {'ixtli': 7, 'hdmil': 6.5}          # marker sizes of the accuracy-compute plots
DOMINATED = '#f4f4f7'                               # fill of the region the front dominates
FRONT = '#d2d2d9'                                   # the step of the front


def draw_curves(ax, x, y):
    """Ixtli at every budget, joined, with its smallest budget and the deployment budget written
    next to its points."""
    for method, spec in CURVE_STYLE.items():
        keys = [p['key'] for p in POINTS if p['method'] == method and p.get('curve')
                and x.get(p['key']) is not None and y.get(p['key']) is not None]
        if len(keys) > 1:
            ax.plot([x[k] for k in keys], [y[k] for k in keys], color=spec['color'], lw=spec['lw'],
                    marker='o', ms=spec['ms'], zorder=spec['zorder'])
    c = CURVE_STYLE['ixtli']['color']
    for k, text, (dx, dy, ha, va) in ((4, '$k$ = 4', (5, -2, 'left', 'top')), (D, str(D), (-4, 4, 'right', 'bottom'))):
        key = f'ixtli{k}'
        if x.get(key) is not None and y.get(key) is not None:
            ax.annotate(text, (x[key], y[key]), xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                        fontsize=7, color=c)


def front(points):
    """Keys of the points that no other point beats in both lower cost and higher AUROC, by cost."""
    keep = [k for k, (x, y) in points.items()
            if not any((x2 <= x and y2 > y) or (x2 < x and y2 >= y) for k2, (x2, y2) in points.items() if k2 != k)]
    return sorted(keep, key=lambda k: points[k][0])


def panel(ax, cohort, axis, x, y, heads):
    """One cohort: every point, the other heads, the annotations and the cost-ratio arrow."""
    lo, hi, y_arrow = y_limits(y, heads)
    ax.plot([x['full']] * len(heads), list(heads.values()), ls='none', marker=OTHER_HEADS['marker'],
            color=OTHER_HEADS['color'], markersize=OTHER_HEADS['markersize'], zorder=2)
    draw_curves(ax, x, y)
    for p in POINTS:
        m = style.METHODS[p['method']]
        if x[p['key']] is None or y[p['key']] is None or (p.get('curve') and p['key'] not in DEPLOY_KEYS):
            continue
        if p['key'] == 'thumbnail' and y['thumbnail'] < lo:
            ax.plot(x['thumbnail'], lo, ls='none', marker=m['marker'], color=m['color'],
                    markersize=MARKER_SIZE['thumbnail'], clip_on=False, zorder=4)
            # the note sits at the top of the panel, above the marker's x, clear of the other points
            ax.annotate(f'{y["thumbnail"]:.2f} (below axis)', (x['thumbnail'], 0.97),
                        xycoords=('data', 'axes fraction'), ha='left', va='top', fontsize=7,
                        color='#6b7579')
            continue
        ax.plot(x[p['key']], y[p['key']], ls='none', marker=m['marker'], color=m['color'],
                markersize=MARKER_SIZE[p['method']], zorder=5 if p['method'] == 'ixtli' else 3)

    ratio = x['full'] / x[DEPLOY_KEY]
    if abs(y[DEPLOY_KEY] - y['full']) <= 0.01:
        ax.annotate('', xy=(x[DEPLOY_KEY], y_arrow), xytext=(x['full'], y_arrow),
                    arrowprops=dict(arrowstyle='->', lw=0.6, color='#444444', shrinkA=0, shrinkB=1))
        ax.text(math.sqrt(x['full'] * x[DEPLOY_KEY]), y_arrow + 0.003, f'{ratio:.0f}×',
                ha='center', va='bottom', fontsize=8, color='#444444')

    # the region the Pareto front dominates, the thumbnail CNN (below the axis) left out of it
    pts = {p['key']: (x[p['key']], y[p['key']]) for p in POINTS
           if (p['key'] != 'thumbnail' or y['thumbnail'] >= lo) and x[p['key']] is not None and y[p['key']] is not None}
    pts.update({f'head {label}': (x['full'], v) for label, v in heads.items()})
    xs = [v[0] for v in pts.values()] + ([x['thumbnail']] if x.get('thumbnail') else [])
    xmin, xmax = min(xs) / 1.6, max(xs) * 1.6
    f = front(pts)
    fx = [pts[k][0] for k in f] + [xmax]
    fy = [pts[k][1] for k in f] + [pts[f[-1]][1]]
    ax.fill_between(fx, fy, lo, step='post', color=DOMINATED, lw=0, zorder=0)
    ax.step(fx, fy, where='post', color=FRONT, lw=0.8, zorder=1)
    print(f'{AXES[axis]["name"]:13s} {cohort:13s} front: {", ".join(f)}')

    ax.set_xscale('log')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(lo, hi)
    step = 0.02 if hi - lo <= 0.14 else 0.05
    ticks = np.arange(math.ceil(lo / step - 1e-9) * step, hi + 1e-9, step)
    ax.set_yticks(np.round(ticks[ticks <= 1.0 + 1e-9], 2))
    ax.grid(axis='y', color='#e5e5e5', lw=0.5)
    ax.set_axisbelow(True)
    ax.set_title(style.COHORTS[cohort])
    ax.set_xlabel(AXES[axis]['xlabel'])
    ax.set_ylabel('Test AUROC')
    return ratio


def legend_handles(drawn):
    """One entry per method drawn in some panel, with the marker of the panels, in the order of
    LEGEND_ORDER."""
    handles = []
    for key in LEGEND_ORDER:
        if key != 'other' and key not in drawn:
            continue
        if key == 'other':
            handles.append(Line2D([], [], ls='none', **OTHER_HEADS))
            continue
        m = style.METHODS[key]
        handles.append(Line2D([], [], ls='none', marker=m['marker'], color=m['color'],
                              markersize=MARKER_SIZE[key], label=LEGEND_LABELS.get(key, m['label'])))
    return handles


def figure(axis, data, cohorts=COHORTS, name=None):
    """Both panels on one cost axis, with the legend below; prints every point drawn."""
    name, unit = name or AXES[axis]['name'], AXES[axis]['unit']
    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE, HEIGHT))
    for ax in axes[len(cohorts):]:
        ax.set_visible(False)
    drawn = set()
    for ax, cohort in zip(axes, cohorts):
        y, heads = data[cohort]
        x = costs(cohort, axis)
        ratio = panel(ax, cohort, axis, x, y, heads)
        for p in POINTS:
            if x[p['key']] is None or y[p['key']] is None:
                print(f'{name:13s} {cohort:13s} {p["key"]:10s} missing')
                continue
            drawn.add(p['method'])
            print(f'{name:13s} {cohort:13s} {p["key"]:10s} x = {x[p["key"]]:10.3f} {unit:6s} '
                  f'y = {y[p["key"]]:.4f}')
        for label, v in heads.items():
            print(f'{name:13s} {cohort:13s} {label:10s} x = {x["full"]:10.3f} {unit:6s} y = {v:.4f}')
        print(f'{name:13s} {cohort:13s} full bag / ixtli at {D} tiles: {ratio:.1f}x')
    # the shaded region is named in the caption, so the legend keeps the width of the text
    fig.subplots_adjust(left=0.075, right=0.995, top=0.90, bottom=0.40, wspace=0.26)
    style.legend_under(fig, [ax for ax in axes if ax.get_visible()], legend_handles(drawn), ncol=5, columnspacing=1.6, handletextpad=0.4,
                       handlelength=1.2)
    return fig


def tradeoff_panel(ax, cohort, x, y):
    """One cohort of the accuracy-compute plot; returns the competitor methods drawn."""
    pts = {k: (x[k], y[k]) for k in x if x[k] is not None and y[k] is not None and k != 'thumbnail'}
    full = pts['full'][1]
    xs = [v[0] for v in pts.values()]
    xmin, xmax = min(xs) / 2.5, max(xs) * 2.5
    lo = math.floor((min(v for _, v in pts.values()) - 0.015) * 50) / 50
    # the arrow runs above the full bag and above ixtli at the deployment budget, with room for its
    # label, but no tick above 1, the largest AUROC
    top = max(full, pts[DEPLOY_KEY][1]) if DEPLOY_KEY in pts else full
    hi = min(math.ceil((top + 0.03) * 50) / 50, 1.015)
    f = front(pts)
    fx = [pts[k][0] for k in f] + [xmax]
    fy = [pts[k][1] for k in f] + [pts[f[-1]][1]]
    ax.fill_between(fx, fy, lo, step='post', color=DOMINATED, lw=0, zorder=0)
    ax.step(fx, fy, where='post', color=FRONT, lw=0.8, zorder=1)
    ax.axhline(full, color='#55555c', lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(xmax / 1.15, full + 0.003, 'full bag', ha='right', va='bottom', fontsize=7, color='#55555c')
    draw_curves(ax, x, y)
    drawn = []
    for k in pts:
        p = next(p for p in POINTS if p['key'] == k)
        method = p['method']
        if p.get('curve') and k not in DEPLOY_KEYS:
            continue
        m = style.METHODS[method]
        ax.plot(*pts[k], ls='none', marker=m['marker'], color=m['color'], ms=TRADEOFF_SIZE.get(method, 5),
                zorder=4 if method == 'ixtli' else 5, mec='white', mew=0.4)     # ixtli, larger, under a point at its cost
        if method not in drawn:
            drawn.append(method)
    ratio = pts['full'][0] / pts[DEPLOY_KEY][0]
    # the arrow says that ixtli reaches the full bag's AUROC at less compute: drawn only where it
    # is within 0.01 of it
    if abs(pts[DEPLOY_KEY][1] - full) <= 0.01:
        ya = top + 0.012
        ax.annotate('', xy=(pts[DEPLOY_KEY][0], ya), xytext=(pts['full'][0], ya),
                    arrowprops=dict(arrowstyle='->', lw=0.7, color='#3a3a40', shrinkA=0, shrinkB=0))
        ax.text(math.sqrt(pts['full'][0] * pts[DEPLOY_KEY][0]), ya + 0.002, f'{ratio:.1f}$\\times$ less compute' if ratio < 10 else f'{ratio:.0f}$\\times$ less compute',
                ha='center', va='bottom', fontsize=7.5, color='#3a3a40')
    print(f'pareto_flops  {cohort:13s} front: {", ".join(f)}; full bag / ixtli at {D} tiles: {ratio:.1f}x')
    for k, (xx, yy) in sorted(pts.items(), key=lambda kv: kv[1][0]):
        print(f'pareto_flops  {cohort:13s} {k:10s} x = {xx:10.3f} TFLOPs y = {yy:.4f}')
    ax.set_xscale('log')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(lo, hi)
    ax.set_yticks([t for t in ax.get_yticks() if lo - 1e-9 <= t <= min(hi, 1.0) + 1e-9])
    ax.set_xlabel(AXES['flops']['xlabel'])
    ax.set_title(style.COHORTS[cohort])
    return drawn


def tradeoff_handles(drawn):
    """One legend entry per method drawn, the curve first, with the markers of the panels."""
    handles = [Line2D([], [], color=CURVE_STYLE[m]['color'], lw=CURVE_STYLE[m]['lw'], marker='o',
                      ms=CURVE_STYLE[m]['ms'], label=f'{style.METHODS[m]["label"]}, $k$ = 4 to {BUDGETS[-1]}')
               for m in CURVE_STYLE if m in drawn]
    return handles + [Line2D([], [], ls='none', marker=style.METHODS[m]['marker'], color=style.METHODS[m]['color'],
                             ms=TRADEOFF_SIZE.get(m, 5), label=style.METHODS[m]['label'])
                      for m in drawn if m not in CURVE_STYLE]


def tradeoff_figure(data):
    """The accuracy-compute plot of the five cohorts on a grid of 2 x 3, the legend in the sixth
    place."""
    from matplotlib.patches import Patch
    fig, grid = plt.subplots(2, 3, figsize=(style.DOUBLE, 4.9))
    axes = grid.ravel()
    drawn = []
    for ax, cohort in zip(axes, FLOPS_COHORTS):
        drawn += [d for d in tradeoff_panel(ax, cohort, costs(cohort, 'flops'), data[cohort][0]) if d not in drawn]
    for ax in grid[:, 0]:
        ax.set_ylabel('Test AUROC')
    handles = tradeoff_handles(drawn)
    handles.append(Patch(color=DOMINATED, label='dominated by the\nPareto front'))
    legend_ax = axes[len(FLOPS_COHORTS)]
    legend_ax.axis('off')
    legend_ax.legend(handles=handles, loc='center', frameon=False, handlelength=1.8)
    fig.subplots_adjust(left=0.075, right=0.99, top=0.95, bottom=0.09, wspace=0.28, hspace=0.42)
    return fig


def tradeoff_grid(data, cohorts):
    """The accuracy-compute plot of the cohorts, two panels a row, with one legend below."""
    from matplotlib.patches import Patch
    rows = (len(cohorts) + 1) // 2
    fig, grid = plt.subplots(rows, 2, figsize=(style.DOUBLE * 0.8, 2.2 * rows), squeeze=False)
    axes = grid.ravel()
    for ax in axes[len(cohorts):]:
        ax.set_visible(False)
    drawn = []
    for ax, cohort in zip(axes, cohorts):
        drawn += [d for d in tradeoff_panel(ax, cohort, costs(cohort, 'flops'), data[cohort][0]) if d not in drawn]
    for ax in grid[:, 0]:
        ax.set_ylabel('Test AUROC')
    handles = tradeoff_handles(drawn) + [Patch(color=DOMINATED, label='dominated by the Pareto front')]
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95 if rows > 1 else 0.9, bottom=0.22 if rows > 1 else 0.4,
                        wspace=0.22, hspace=0.5)
    style.legend_under(fig, [ax for ax in grid[-1] if ax.get_visible()], handles, ncol=4, columnspacing=1.4, handletextpad=0.4, handlelength=1.6)
    return fig


def main():
    style.setup()
    data = {cohort: aurocs(cohort) for cohort in FLOPS_COHORTS}
    # the other cohorts on the axes of the main figure (make_pareto_curves.py), and the measured
    # time on the four timed cohorts
    style.save(tradeoff_grid(data, [c for c in style.ORDER if c not in COHORTS]), 'pareto_flops')
    # the measured time, once the text gives the times at the deployment budget
    import os
    if style.TIMED_AT_DEPLOY and os.path.exists(os.path.join(style.ROOT, 'cost', style.TIME_SUMMARY + '.csv')):
        style.save(figure('time', data, COHORTS, 'pareto_time'), 'pareto_time')
        # the other two timed cohorts once ixtli is timed there at the deployment budget
        t = style.cost(style.TIME_SUMMARY)
        if all(((t.cohort == c) & (t.method == f'ixtli k = {D}')).any() for c in MORE_COHORTS):
            style.save(figure('time', data, MORE_COHORTS, AXES['time_more']['name']), AXES['time_more']['name'])
        else:
            print('the other timed cohorts lack the deployment budget: pareto_more is left as it is')
    else:
        print('times at the deployment budget not used yet: the time figures are left as they are')


if __name__ == '__main__':
    main()
