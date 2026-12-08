"""Decision curves on TCGA-BRCA ER in the "interventions avoided" form.

Where ER status cannot be measured, endocrine therapy is given to every patient ("treat all").
A model withholds it from the patients whose P(ER+) is below a threshold probability p_t. Against
treat all, the net treatments avoided per 100 patients are (TN - FN (1 - p_t) / p_t) / n * 100:
the unnecessary treatments avoided minus the treatments wrongly withheld, weighted by the odds
that p_t implies (Vickers and Elkin, 2006). Treat none withholds every treatment,
(n_neg - n_pos (1 - p_t) / p_t) / n * 100. The range of clinical utility of a method is the
longest run of thresholds (step 0.01) where its curve is above both strategies.

The unit is the patient, the unit of the treatment decision: the mean P(ER+) over the
patient's slides and the majority of their IHC labels (one patient of 1,232 has discordant
slides, none is tied), from the pooled test predictions of the ten folds read as
``scripts/result_statistics.py`` reads them. For the methods that draw their tiles, each curve
is the mean over the 30 draws; the band of ixtli at the deployment budget is the 95% interval from 1,000
resamples of the patients, the same resamples for every curve, so that the differences of the
ranges between methods are paired. The top panel draws the range of clinical utility of every
method; the shading is that of ixtli at the deployment budget. The full-bag ABMIL, which reads every tile, is the
reference. The ranges and a few points of each curve are
printed.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Patch

import style

sys.path.insert(0, os.path.join(style.HERE, '..', '..', 'scripts'))
from result_statistics import load, read_groups  # noqa: E402

COHORTS = ['tcga_brca_er']                           # one block per cohort, top to bottom
T = np.round(np.arange(0.01, 1.0, 0.01), 2)
SHADE = '#4c72b0'
DASHED = (0, (3, 1))
# label, run, strategy, budget, evaluation directory, colour, line width, dashes; top to bottom
D, ZOOM = style.DEPLOY, style.ZOOMMIL_DEPLOY
CURVES = [
    ('Full bag (ABMIL)', 'abmil_nodropout', 'random', 0, 'evaluation', style.METHODS['full']['color'], 1.0, None),
    (f'Ixtli, $k = {D}$', 'ixtli_temp05_seed32', 'selector_sample', D, 'evaluation',
     style.METHODS['ixtli']['color'], 1.3, None),
    ('ZoomMIL', ZOOM['run'], 'zoommil', ZOOM['k'], ZOOM['evaluation'], style.METHODS['zoommil']['color'], 0.8, DASHED),
    ('HDMIL', 'hdmil', 'hdmil_threshold', None, 'evaluation', style.METHODS['hdmil']['color'], 0.8, DASHED),
    (f'ADMIL, $k = {D}$', 'admil', 'admil', D, 'evaluation', style.METHODS['admil']['color'], 0.8, DASHED),
    (f'Attention sampling, $k = {D}$', 'ats', 'ats', D, 'evaluation_trained_k64', style.METHODS['ats']['color'],
     0.8, DASHED),
]
IXTLI = f'Ixtli, $k = {D}$'


def groups_of(cohort):
    """Patient of every slide, from the label file of the cohort's local cohort file."""
    path = style.cohort_file(cohort)
    with open(path) as fh:
        labels = yaml.safe_load(fh)['labels']
    if not os.path.isabs(labels):
        labels = os.path.join(os.path.dirname(path), labels)
    return read_groups(labels)[0]


def patients(cohort, run, strategy, budget, evaluation, groups):
    """Majority label and mean P(ER+) of every patient in each draw, [patients] and [patients, draws]."""
    ids, y, p, _ = load(style.ROOT, f'{cohort}/{run}', strategy, budget, evaluation)
    _, inv = np.unique([groups.get(i, i) for i in ids], return_inverse=True)
    n = np.bincount(inv)
    prob = np.stack([np.bincount(inv, weights=p[:, d, 1]) / n for d in range(p.shape[1])], 1)
    return (np.bincount(inv, weights=y) / n >= 0.5).astype(int), prob


def avoided(below, label, weights):
    """Net treatments avoided per 100 patients against treat all; ``below`` is the fraction of
    the draws in which each patient falls below each threshold, [patients, thresholds], and
    ``weights`` the patients' weights, [patients] or [resamples, patients]."""
    tn = weights @ (below * (label == 0)[:, None])
    fn = weights @ (below * (label == 1)[:, None])
    return (tn - fn * (1 - T) / T) / weights.sum(-1, keepdims=True) * 100


def utility_range(curve, none):
    """First and last threshold of the longest run where ``curve`` is above treat all and none."""
    ok = np.concatenate([[0], ((curve > 0) & (curve > none)).astype(int), [0]])
    starts, ends = np.flatnonzero(np.diff(ok) == 1), np.flatnonzero(np.diff(ok) == -1) - 1
    i = int(np.argmax(ends - starts))
    return T[starts[i]], T[ends[i]]


def curves_of(cohort):
    """Every curve of one cohort with its 95% band, the treat-none line, the ranges of clinical
    utility and, from the same resamples of the patients for every curve, the widths of the ranges."""
    groups = groups_of(cohort)
    rng = np.random.default_rng(32)
    curves, boots, weights = {}, {}, None
    for name, run, strategy, budget, evaluation, *_ in CURVES:
        label, prob = patients(cohort, run, strategy, budget, evaluation, groups)
        below = (prob[:, :, None] < T[None, None, :]).mean(1)
        if weights is None:
            weights = np.stack([np.bincount(rng.integers(0, len(label), len(label)), minlength=len(label))
                                for _ in range(1000)]).astype(float)
        point = avoided(below, label, np.ones(len(label)))
        boot = avoided(below, label, weights)
        curves[name] = (point, np.percentile(boot, 2.5, 0), np.percentile(boot, 97.5, 0))
        boots[name] = boot
    n_pos, n_neg = int(label.sum()), int((label == 0).sum())
    none = (n_neg - n_pos * (1 - T) / T) / (n_pos + n_neg) * 100
    ranges = {name: utility_range(c[0], none) for name, c in curves.items()}
    widths = {name: np.array([np.diff(utility_range(c, none))[0] for c in b]) for name, b in boots.items()}
    return dict(curves=curves, none=none, ranges=ranges, widths=widths, n_pos=n_pos, n_neg=n_neg)


def block(fig, cohort, d, legend):
    """The range bars above the curves of one cohort."""
    curves, none, ranges = d['curves'], d['none'], d['ranges']
    top, ax = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[1, 2.4], hspace=0.08))
    lo, hi = ranges[IXTLI]
    ax.axvspan(lo, hi, color=SHADE, alpha=0.10, lw=0, zorder=0)
    for a in (top, ax):
        for x in (lo, hi):
            a.axvline(x, color=SHADE, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
    for row, (name, *_, color, lw, dashes) in enumerate(CURVES):
        r0, r1 = ranges[name]
        top.plot([r0, r1], [row, row], color=color, lw=2.4 if name == IXTLI else 1.8, solid_capstyle='butt')
    top.set_ylim(len(CURVES) - 0.4, -0.6)
    top.set_yticks(range(len(CURVES)))
    top.set_yticklabels([f'{c[0]}:  {ranges[c[0]][0]:.2f}\u2013{ranges[c[0]][1]:.2f}' for c in CURVES], fontsize=6)
    top.yaxis.tick_right()
    top.tick_params(axis='y', length=0, pad=4)
    top.tick_params(axis='x', length=0)
    for side in ('top', 'left', 'right', 'bottom'):
        top.spines[side].set_visible(False)
    top.set_title(f'{style.COHORTS[cohort]} ({d["n_pos"] + d["n_neg"]:,} patients): range of clinical utility, '
                  'thresholds above treat all and treat none', fontsize=7, loc='left', pad=3)

    ax.axhline(0, color='#7f7f7f', lw=0.9, ls=(0, (4, 2)), zorder=2, label='Treat all')
    ax.plot(T, none, color='#7f7f7f', lw=1.0, ls=(0, (1, 1.3)), zorder=2, label='Treat none')
    for name, *_, color, lw, dashes in reversed(CURVES):
        p, a, b = curves[name]
        if name == IXTLI:
            ax.fill_between(T, a, b, color=color, alpha=0.18, lw=0, zorder=3)
        ax.plot(T, p, color=color, lw=lw, zorder=5 if name == IXTLI else 4, label=name,
                **({} if dashes is None else {'ls': dashes}))
    ax.set_xlim(0, 1)
    peak = max(c[0].max() for c in curves.values())
    ax.set_ylim(-10, 10 * np.ceil((peak + 5) / 10))
    ax.set_xlabel('Threshold probability $p_t$ of ER+ below which therapy is withheld')
    ax.set_ylabel('Net treatments avoided against\ntreat all (per 100 patients)')
    for x0, x1, text, ha in ((0.30, 0.02, 'minimizing undertreatment', 'left'),
                             (0.70, 0.98, 'minimizing overtreatment', 'right')):
        ax.annotate('', xy=(x1, -0.29), xytext=(x0, -0.29), xycoords='axes fraction',
                    arrowprops=dict(arrowstyle='->', lw=0.6, color='#7f7f7f'))
        ax.text(x1, -0.33, text, transform=ax.transAxes, fontsize=6.5, color='#7f7f7f', ha=ha, va='top')
    if legend:
        h, l = ax.get_legend_handles_labels()
        order = [l.index(c[0]) for c in CURVES] + [l.index('Treat all'), l.index('Treat none')]
        ax.legend([h[i] for i in order] + [Patch(color=SHADE, alpha=0.18)],
                  [l[i] for i in order] + [f'range of clinical utility\nof Ixtli, $k = {D}$'], loc='upper left',
                  bbox_to_anchor=(1.02, 1.0), fontsize=6.5, frameon=False, handlelength=2.2)
    fig.subplots_adjust(left=0.12, right=0.66, top=0.92, bottom=0.21)


def main():
    style.setup()
    data = {cohort: curves_of(cohort) for cohort in COHORTS}
    fig = plt.figure(figsize=(5.0, 3.55 * len(COHORTS)))
    for sub, cohort in zip(fig.subfigures(len(COHORTS), 1, squeeze=False)[:, 0], COHORTS):
        block(sub, cohort, data[cohort], legend=cohort == COHORTS[0])
    style.save(fig, 'decision')
    for cohort, d in data.items():
        print(f'{cohort}: {d["n_pos"] + d["n_neg"]} patients, {d["n_pos"]} ER+, {d["n_neg"]} ER-')
        for name in d['curves']:
            if name != IXTLI:
                w = d['widths'][IXTLI] - d['widths'][name]
                print(f'  range of Ixtli minus {name:30s} {w.mean():+.2f} [{np.percentile(w, 2.5):+.2f}, '
                      f'{np.percentile(w, 97.5):+.2f}]')
        for name, (p, a, b) in d['curves'].items():
            r0, r1 = d['ranges'][name]
            print(f'  {name:32s} range {r0:.2f}-{r1:.2f} (width {r1 - r0:.2f}); '
                  + ', '.join(f'p_t {t}: {p[T == t][0]:.1f} [{a[T == t][0]:.1f}, {b[T == t][0]:.1f}]'
                              for t in (0.3, 0.5, 0.8)))


if __name__ == '__main__':
    main()
