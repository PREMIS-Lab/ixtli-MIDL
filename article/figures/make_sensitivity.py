"""Sensitivity of ixtli to its settings on TCGA-BRCA ER.

Ten small panels in two rows. Each panel varies one setting of the method and shows the AUROC
at the deployment budget (filled circles) and at 4 tiles (hollow circles) as the mean and standard
deviation over the ten folds. The T = 1 reference run (``ixtli_seed32``) is marked by a grey
band, and the AUROC of the full-bag ABMIL model is the dashed line of every panel. The ten
panels share one y axis, so that the spread of every setting can be compared. The first
row holds the numeric settings (alignment weight, initial temperature of the relaxed top-k,
sampling temperature, k_max, thumbnail size); the second row the discrete choices (training
branches, relaxed top-k, selection at test time, head, selector).

Every value is read from ``<root>/tcga_brca_er/<run>/evaluation/fold_{k}_metrics.csv`` for the
strategy ``selector_sample`` (``selector_topk`` for the top-k entry of panel h, ``random`` for
the run trained without a selector in panel j). A run with a missing fold is reported and
left out of its panel. The script prints every plotted value.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

import style

COHORT = 'tcga_brca_er'
REF = style.REFERENCE_T1
SAMPLE = 'selector_sample'
BUDGETS = (style.DEPLOY, 4)                         # filled and hollow markers
RED = style.METHODS['ixtli']['color']
BLACK = style.METHODS['full']['color']
BAND = '#e9e9e9'
DX = 0.13                                           # horizontal offset between the two budgets

# Each panel: its axis label and the (tick label, run, strategy) of every setting.
PANELS = [
    (r'(a) Alignment weight $\lambda$',
     [('0', 'ixtli_align0_seed32', SAMPLE), ('0.3', 'ixtli_align03_seed32', SAMPLE),
      ('1', REF, SAMPLE), ('3', 'ixtli_align3_seed32', SAMPLE)]),
    (r'(b) Initial $\tau$',
     [('0.1', 'ixtli_tau01_seed32', SAMPLE), ('0.3', REF, SAMPLE),
      ('1.0', 'ixtli_tau10_seed32', SAMPLE)]),
    (r'(c) Sampling $T$',
     [('0.5', 'ixtli_temp05_seed32', SAMPLE), ('1', REF, SAMPLE),
      ('2', 'ixtli_temp2_seed32', SAMPLE)]),
    (r'(d) $k_{\max}$ (tiles)',
     [('16', 'ixtli_k16_seed32', SAMPLE), ('64', REF, SAMPLE),
      ('256', 'ixtli_k256_seed32', SAMPLE)]),
    ('(e) Thumbnail (px)',
     [('512', 'ixtli_thumb512_seed32', SAMPLE), ('1024', REF, SAMPLE),
      ('2048', 'ixtli_thumb2048_seed32', SAMPLE)]),
    ('(f) Training branches',
     [('one, k = 64', 'ixtli_kfixed_seed32', SAMPLE), ('one, drawn k', 'ixtli_kdrawn_seed32', SAMPLE),
      (r'three, top = $k_{\max}$', 'ixtli_topmax_seed32', SAMPLE), ('three, top = bag', REF, SAMPLE)]),
    ('(g) Relaxed top-k',
     [('closed form', REF, SAMPLE), ('Sinkhorn', 'ixtli_sinkhorn_seed32', SAMPLE),
      ('straight-through', 'ixtli_st_seed32', SAMPLE)]),
    ('(h) Test selection',
     [('sampling', REF, SAMPLE), ('top-k', REF, 'selector_topk')]),
    ('(i) Head',
     [('ABMIL', REF, SAMPLE), ('+ instance loss', 'ixtli_clust_seed32', SAMPLE),
      ('CLAM-MB', 'ixtli_clammb_seed32', SAMPLE), ('DSMIL', 'ixtli_dsmil_seed32', SAMPLE),
      ('ACMIL', 'ixtli_acmil_seed32', SAMPLE)]),
    ('(j) Selector',
     [('U-Net', REF, SAMPLE), ('none (random tiles)', 'ixtli_noselector_seed32', 'random'),
      ('pool by scores', 'ixtli_poolsel_seed32', SAMPLE)]),
]
ROWS = (PANELS[:5], PANELS[5:])


def auroc_at(frames, run, strategy, missing):
    """Mean over the folds of the AUROC of a run at the deployment budget and at 4 tiles, with its uncertainty:
    the standard deviation over the 30 draws, averaged over the folds (zero when the strategy
    does not draw).

    ``frames`` caches the metrics of every run; a run with a missing fold yields NaN and is
    recorded in ``missing``.
    """
    if run not in frames:
        frames[run] = style.metrics(COHORT, run)
    df = frames[run]
    if df.empty:
        missing.add(run)
        return {k: (np.nan, np.nan) for k in BUDGETS}
    c = style.curve(df, strategy).set_index('k')
    draw_std = df[df.strategy == strategy].groupby('k').auroc_std.mean()
    out = {}
    for k in BUDGETS:
        if k in c.index:
            out[k] = (float(c.loc[k, 'mean']), float(draw_std.get(k, 0.0)))
        else:
            missing.add(f'{run}/{strategy} at k = {k}')
            out[k] = (np.nan, np.nan)
    return out


def draw_panel(ax, label, entries, values, full_mean, rotate):
    """One panel: the band of the reference, the full-bag line and the two series."""
    x = np.arange(len(entries))
    for i, (_, run, strategy) in enumerate(entries):
        if run == REF and strategy == SAMPLE:
            ax.axvspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
    ax.axhline(full_mean, color=BLACK, ls='--', lw=0.8, zorder=1)
    for k, dx, mfc in ((style.DEPLOY, -DX, RED), (4, DX, 'white')):
        m = np.array([values[i][k][0] for i in range(len(entries))])
        s = np.array([values[i][k][1] for i in range(len(entries))])
        ax.errorbar(x + dx, m, yerr=s, fmt='o', color=RED, mfc=mfc, mec=RED, mew=0.9,
                    ecolor=RED, elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries])
    ax.set_xlim(-0.6, len(entries) - 0.4)
    ax.set_xlabel(label, labelpad=2)
    if rotate:
        # Rotated tick labels have different heights, so the axis labels of the row are
        # placed at one common height below them.
        plt.setp(ax.get_xticklabels(), rotation=35, ha='right', rotation_mode='anchor')
        ax.xaxis.set_label_coords(0.5, -0.78)
    ax.yaxis.grid(True, color='#e5e5e5', lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis='x', length=0)


def main():
    style.setup()
    frames, missing = {}, set()
    full_mean, full_std = style.full_bag(COHORT)
    print(f'full bag ABMIL (every tile): {full_mean:.4f} +- {full_std:.4f}')

    fig = plt.figure(figsize=(style.DOUBLE, 3.2))
    outer = fig.add_gridspec(2, 1, left=0.07, right=0.995, top=0.93, bottom=0.27, hspace=0.42)
    print(f'{"panel":<36} {"setting":<22} {"run":<26} {"strategy":<16} '
          f'{"auroc@" + str(style.DEPLOY):>10} {"std":>7} {"auroc@4":>9} {"std":>7}')
    # Every panel shares the y axis of the first one, so that the ten panels have one scale.
    first = None
    for r, row in enumerate(ROWS):
        inner = outer[r].subgridspec(1, len(row), wspace=0.16,
                                     width_ratios=[len(p[1]) + 2 for p in row])
        for j, (label, entries) in enumerate(row):
            ax = fig.add_subplot(inner[0, j], sharey=first)
            first = first or ax
            values = [auroc_at(frames, run, strategy, missing) for _, run, strategy in entries]
            for (tick, run, strategy), v in zip(entries, values):
                print(f'{label:<36} {tick:<22} {run:<26} {strategy:<16} '
                      f'{v[style.DEPLOY][0]:10.4f} {v[style.DEPLOY][1]:7.4f} {v[4][0]:9.4f} {v[4][1]:7.4f}')
            draw_panel(ax, label, entries, values, full_mean, rotate=(r == 1))
            if j:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel('AUROC')
    first.set_ylim(0.76, 0.95)
    first.yaxis.set_major_locator(plt.MultipleLocator(0.05))
    first.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
    print(f'y limits of every panel: {first.get_ylim()}')

    handles = [
        Line2D([], [], color=RED, marker='o', ls='none', label=f'Ixtli, {style.DEPLOY} tiles'),
        Line2D([], [], color=RED, marker='o', mfc='white', mew=0.9, ls='none', label='Ixtli, 4 tiles'),
        Line2D([], [], color=BLACK, ls='--', lw=0.8, label=style.METHODS['full']['label']),
    ]
    fig.legend(handles=handles, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.0),
               columnspacing=2.0, handlelength=1.6, borderaxespad=0.0)
    if missing:
        print('left out (missing folds or budgets): ' + ', '.join(sorted(missing)))
    style.save(fig, 'sensitivity')


if __name__ == '__main__':
    main()
