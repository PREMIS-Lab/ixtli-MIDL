"""Test AUROC against the inference compute per slide on TCGA-BRCA ER and CAMELYON17, with a curve
for every method that has a tile budget and a point for every method that has none.

``pareto.pdf`` (main text). The compute of each point is ``gflops_mean`` / 1000 of
``<root>/cost/<style.FLOPS>.csv`` (``scripts/cost_flops.py``), on a log axis; its AUROC is the
mean over the ten folds of ``<root>/<cohort>/<run>/evaluation/fold_{0..9}_metrics.csv``.

Curves, from 4 tiles to 4096 and then every tile: ixtli (``ixtli_temp05_seed32``, weighted
sampling), random tiles given to the full-bag ABMIL (``abmil_nodropout``), attention sampling (its
model trained at 64 tiles, ``ats/evaluation_trained_k64``), ADMIL (run ``admil``) and EAGLE (run
``eagle``, without a point for every tile, which it was not evaluated on). With every
tile, ixtli costs the full bag's encoder passes plus its U-Net, attention sampling the same passes
plus its attention network, random tiles are the full bag itself, and ADMIL's model is its
teacher, the ABMIL it trains on every tile, at the full bag's cost since PriorNet then has nothing
to choose. Attention sampling at a budget without a row of the cost file costs random tiles plus
its attention network. The point of each curve at the deployment budget ``style.DEPLOY`` is
drawn larger, and a dotted line marks the compute of that budget.

Points: the full bag (ABMIL on every tile), ZoomMIL at the deployment budget (its model for
k = 16 zooming into 64 tiles per level at test, ``style.ZOOMMIL_DEPLOY``), HDMIL at its own
threshold and the oracle attention top-k at the deployment budget, whose compute is the full bag's.
LRMIL is the point of its 10x student, which reads every tile of that magnification.

The full bag's AUROC is a dashed line, the arrow above it the ratio of the full bag's compute to
ixtli's at the deployment budget, and the region that the Pareto front of every point dominates is
shaded. Every (x, y) pair drawn is printed, so that the figure can be checked against the tables.
"""
import math

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style

COHORTS = ['tcga_brca_er', 'camelyon17']
BUDGETS = (4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
D = style.DEPLOY
ZOOM = style.ZOOMMIL_DEPLOY
ATS_EVAL = 'evaluation_trained_k64'
DOMINATED, FRONT = '#f4f4f7', '#d2d2d9'
CURVE_ORDER = ['ixtli', 'random', 'ats', 'admil', 'eagle']
POINT_ORDER = ['full', 'zoommil', 'hdmil', 'lrmil', 'oracle']
POINT_NOTE = {'oracle': f', {D} tiles', 'zoommil': f', {D} tiles', 'lrmil': ', every tile at $10\\times$'}
CURVE_LABELS = {'ixtli': 'Ixtli, $k$ = 4 to every tile', 'random': 'Random tiles', 'ats': 'Attention sampling',
                'admil': 'ADMIL', 'eagle': 'EAGLE'}


def auroc(cohort, run, strategy, k, evaluation='evaluation'):
    """Mean over the ten folds of the AUROC of one strategy at one budget (None: any k); None when
    the run has no complete evaluation or no row of the strategy."""
    df = style.metrics(cohort, run, evaluation)
    if df.empty:
        return None
    rows = df[df.strategy == strategy]
    if k is not None:
        rows = rows[rows.k == k]
    return float(rows.auroc.mean()) if len(rows) == 10 else None


def series(cohort):
    """The curves, as lists of (k, TFLOPs, AUROC) with k = 0 for every tile, and the points."""
    f = style.cost(style.FLOPS.format(cohort=cohort)).set_index('method')['gflops_mean'] / 1000
    unet = f['ixtli, k = 4'] - f['random or grid, k = 4']
    ats_net = f['attention sampling, k = 4'] - f['random or grid, k = 4']
    every = f['every tile, ABMIL gated']
    budgets = {
        'ixtli': [(f[f'ixtli, k = {k}'], auroc(cohort, *style.CURVES['ixtli'], k)) for k in BUDGETS],
        'random': [(f[f'random or grid, k = {k}'], auroc(cohort, *style.CURVES['random'], k)) for k in BUDGETS],
        'ats': [(f.get(f'attention sampling, k = {k}', f[f'random or grid, k = {k}'] + ats_net),
                 auroc(cohort, 'ats', 'ats', k, ATS_EVAL)) for k in BUDGETS],
        'admil': [(f[f'ADMIL, k = {k}'], auroc(cohort, 'admil', 'admil', k)) for k in BUDGETS],
        'eagle': [(f.get(f'EAGLE, k = {k}'), auroc(cohort, 'eagle', 'eagle', k)) for k in BUDGETS],
    }
    ends = {'ixtli': (every + unet, auroc(cohort, *style.CURVES['ixtli'], 0)),
            'random': (every, auroc(cohort, *style.CURVES['random'], 0)),
            'ats': (every + ats_net, auroc(cohort, 'ats', 'ats', 0, ATS_EVAL)),
            'admil': (every, auroc(cohort, 'admil', 'admil_teacher', 0)),
            'eagle': (None, None)}
    curves = {}
    for m, pts in budgets.items():
        curves[m] = [(k, x, y) for k, (x, y) in zip(BUDGETS, pts) if x is not None and y is not None]
        if ends[m][1] is not None:
            curves[m].append((0, *ends[m]))
    points = {
        'full': (every, auroc(cohort, 'abmil_nodropout', 'random', 0)),
        'zoommil': (f[ZOOM['flops']], auroc(cohort, ZOOM['run'], 'zoommil', ZOOM['k'], ZOOM['evaluation'])),
        'hdmil': (f['HDMIL (its threshold)'], auroc(cohort, 'hdmil', 'hdmil_threshold', None)),
        'lrmil': (f['LRMIL proxy (every 10x cell)'], auroc(cohort, 'lrmil', 'lrmil_10x', 0)),
        'oracle': (f[f'attention oracle, k = {D}'], auroc(cohort, *style.CURVES['oracle'], D)),
    }
    return curves, {m: p for m, p in points.items() if p[1] is not None}


def front(pts):
    """The points that no other point beats in both lower compute and higher AUROC, by compute."""
    return sorted(p for p in pts
                  if not any((q[0] <= p[0] and q[1] > p[1]) or (q[0] < p[0] and q[1] >= p[1]) for q in pts if q != p))


def panel(ax, cohort, curves, points):
    """One cohort: the curves, the points, the deployment budget, the front and the cost ratio."""
    deploy = {m: next(((x, y) for k, x, y in pts if k == D), None) for m, pts in curves.items()}
    xy = {m: [(x, y) for _, x, y in pts] for m, pts in curves.items()}
    allpts = [p for pts in xy.values() for p in pts] + list(points.values())
    xmin, xmax = min(p[0] for p in allpts) / 1.8, max(p[0] for p in allpts) * 1.8
    lo = math.floor((min(p[1] for p in allpts) - 0.01) * 50) / 50
    full = points['full'][1]
    ix4 = next((x, y) for k, x, y in curves['ixtli'] if k == 4)
    top = max(full, deploy['ixtli'][1])
    hi = min(math.ceil((top + 0.03) * 50) / 50, 1.0)
    fr = front(allpts)
    fx, fy = [p[0] for p in fr] + [xmax], [p[1] for p in fr] + [fr[-1][1]]
    ax.fill_between(fx, fy, lo, step='post', color=DOMINATED, lw=0, zorder=0)
    ax.step(fx, fy, where='post', color=FRONT, lw=0.8, zorder=1)
    ax.axhline(full, color='#55555c', lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(xmin * 1.15, full + 0.003, 'full bag', ha='left', va='bottom', fontsize=7, color='#55555c')
    # the deployment budget: one dotted line through every curve, and a larger marker on each
    ax.axvline(deploy['ixtli'][0], color='#8a8a92', lw=0.6, ls=(0, (1, 2)), zorder=1)
    ax.text(deploy['ixtli'][0] * 1.08, lo + 0.004, f'{D} tiles', ha='left', va='bottom', fontsize=7, color='#6a6a72')
    for m in CURVE_ORDER[::-1]:
        if not xy[m]:
            continue
        s, big = style.METHODS[m], m == 'ixtli'
        ax.plot(*zip(*xy[m]), color=s['color'], lw=1.3 if big else 0.9, marker=s['marker'], ms=3.2 if big else 2.6,
                zorder=6 if big else 3, alpha=1 if big else 0.9)
        if deploy[m] is not None:
            ax.plot(*deploy[m], ls='none', marker=s['marker'], ms=6.5 if big else 4.6, color=s['color'],
                    mec='white', mew=0.5, zorder=8 if big else 7)
    ax.annotate('$k$ = 4', ix4, xytext=(5, -2), textcoords='offset points', ha='left', va='top', fontsize=7,
                color=style.METHODS['ixtli']['color'])
    for m in points:
        s = style.METHODS[m]
        ax.plot(*points[m], ls='none', marker=s['marker'], color=s['color'], ms=6.5 if m == 'hdmil' else 5,
                mec='white', mew=0.4, zorder=5)
    ratio = points['full'][0] / deploy['ixtli'][0]
    # the arrow says that ixtli reaches the full bag's AUROC with less compute: drawn only where it
    # is within 0.01 of it
    if abs(deploy['ixtli'][1] - full) <= 0.01:
        ya = top + 0.012
        ax.annotate('', xy=(deploy['ixtli'][0], ya), xytext=(points['full'][0], ya),
                    arrowprops=dict(arrowstyle='->', lw=0.7, color='#3a3a40', shrinkA=0, shrinkB=0))
        ax.text(math.sqrt(points['full'][0] * deploy['ixtli'][0]), ya + 0.002, f'{ratio:.0f}$\\times$ less compute',
                ha='center', va='bottom', fontsize=7.5, color='#3a3a40')
    ax.set_xscale('log')
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(lo, hi)
    ax.set_xlabel('Compute per slide (TFLOPs)')
    ax.set_title(style.COHORTS[cohort])
    for m, pts in curves.items():
        for k, x, y in pts:
            print(f'pareto        {cohort:13s} {m:8s} k = {k if k else "all":>4} x = {x:10.3f} TFLOPs y = {y:.4f}')
    for m, (x, y) in points.items():
        print(f'pareto        {cohort:13s} {m:8s}          x = {x:10.3f} TFLOPs y = {y:.4f}')
    print(f'pareto        {cohort:13s} full bag / ixtli at {D} tiles: {ratio:.1f}x')


def main():
    style.setup()
    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE, 3.1))
    for ax, cohort in zip(axes, COHORTS):
        panel(ax, cohort, *series(cohort))
    axes[0].set_ylabel('Test AUROC')
    handles = [Line2D([], [], color=style.METHODS[m]['color'], lw=1.3 if m == 'ixtli' else 0.9,
                      marker=style.METHODS[m]['marker'], ms=3.2 if m == 'ixtli' else 2.6, label=CURVE_LABELS[m])
               for m in CURVE_ORDER]
    handles += [Line2D([], [], ls='none', marker=style.METHODS[m]['marker'], color=style.METHODS[m]['color'],
                       ms=6.5 if m == 'hdmil' else 5,
                       label=style.METHODS[m]['label'] + POINT_NOTE.get(m, ''))
                for m in POINT_ORDER]
    handles.append(Patch(color=DOMINATED, label='dominated by the Pareto front'))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.925, bottom=0.30, wspace=0.22)
    style.legend_under(fig, axes, handles, ncol=5, columnspacing=1.4, handletextpad=0.4, handlelength=1.8)
    style.save(fig, 'pareto')


if __name__ == '__main__':
    main()
