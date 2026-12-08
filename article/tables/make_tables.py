"""LaTeX tables of the paper, built from the evaluations, the statistics and the cost files.

Every table is a complete booktabs ``tabular`` without ``table`` environment or caption, written
to ``article/tables/<name>.tex``. Unless a table says otherwise, a cell is the mean and standard
deviation over the ten folds (``ddof = 1``) of the per-fold metric, and the best value of each
column within a group of rows is set in bold.

main.tex
    AUROC of the selections at the deployment budget (``style.DEPLOY``: ixtli, ZoomMIL, HDMIL,
    ADMIL, EAGLE, LRMIL, which reads every 10x tile, and attention sampling, then random tiles, the
    regular grid, the hematoxylin top-k and the oracle attention top-k) and, below them, of the
    full-bag models with every tile and the thumbnail CNN, on the public cohorts, a dash where a
    model was not trained. The two compute columns are the
    TFLOPs per slide of ``COST_COHORT`` of the foundation encoder and of the whole method, none
    of them in bold. Source: ``<cohort>/<run>/evaluation/fold_*_metrics.csv`` and
    ``cost/<cohort>_flops_deploy<k>.csv``.
ablation.tex
    The ablations on TCGA-BRCA ER at the deployment budget and at 4 tiles with their differences to the T = 1
    reference (``ixtli_seed32``); nothing in bold, every variant is read against the reference.
ablation_star.tex
    The ablations that ran on every cohort, at the deployment budget and at 4 tiles.
ablation_components.tex
    The component ablation of the main text on TCGA-BRCA ER at T = 0.5, at the deployment budget
    and at 64 tiles: one row per variant with a tick for each component it keeps, the mean test
    AUROC over the ten folds and a star where the paired Wilcoxon test over the folds against ixtli
    gives p < 0.05; ixtli, with every component, is the last row.
efficiency.tex
    Encoder passes (mean), TFLOPs and median seconds per slide of each method on TCGA-BRCA ER.
    Source: ``cost/<cohort>_counts.csv``, ``cost/<cohort>_flops.csv`` and
    ``cost/time_summary.csv``. The training GPU-hours, measured on different GPUs, are in
    gpu_hours.tex only.
encoders.tex
    Full bag, ixtli and random tiles with CONCH v1.5, Virchow2 and H-optimus-0 features.
tests.tex
    Pooled AUROC differences with bootstrap intervals and folds won, from
    ``stats/<cohort>_tests.csv``.
calibration.tex
    ECE and Brier score from ``stats/<cohort>_rows.csv``; the Brier score, a proper scoring rule,
    is the one compared (bold), the binned ECE is descriptive.
intervals.tex
    Every metric of the pooled test predictions with its 95% patient-bootstrap interval: AUROC,
    Brier score, ECE, balanced accuracy and MCC, from ``stats/<cohort>_rows.csv``.
perclass.tex
    One-vs-rest AUROC of every class with its interval on the multi-class cohorts, from
    ``stats/<cohort>_perclass.csv``.
subgroups.tex
    AUROC by center of origin with its interval on TCGA-BRCA ER and CAMELYON17, from
    ``stats/<cohort>_subgroups.csv`` (``scripts/subgroup_statistics.py``).
lesion_overlap.tex
    Dice at the lesion size, largest Dice and AUPRC of the selector's scores, the full-bag
    attention and the haematoxylin density against the annotated lesions of CAMELYON17.
bcss.tex
    Composition of the tiles that ixtli, random tiles and the oracle attention top-k choose inside the
    pathologists' regions of BCSS on TCGA-BRCA ER, from ``stats/tcga_brca_er_bcss.csv``
    (``scripts/bcss_tissue.py``).
operating.tex
    Sensitivity and specificity of ER-positive at the model's decision, LR+ and the specificity
    at 95 % sensitivity, each with its interval, on TCGA-BRCA ER, from
    ``stats/<cohort>_rows.csv``.
a7.tex, a7_extended.tex
    Classifiers crossed with the selections that feed them (random, own attention, ixtli's
    selector), using ``evaluation_selector-ixtli_temp05_seed32`` for the full-bag heads.
balacc_mcc.tex
    Balanced accuracy and Matthews correlation coefficient of the pooled test predictions with
    every tile, at the deployment budget and at 4 tiles, from ``<STATS>/<cohort>_rows.csv``.
smallest_k.tex
    Smallest budget whose mean AUROC reaches 95 % and 99 % of the full-bag ABMIL AUROC.
gpu_hours.tex
    Training GPU-hours and GPU type from ``cost/training_gpu_hours.csv``.
perfold.tex
    Per-fold AUROC of ixtli, the full bag, random tiles and the oracle attention top-k, one block per
    cohort.

Run from the repository root with ``IXTLI_OUTPUT`` set::

    IXTLI_OUTPUT=/path/to/outputs .venv/bin/python article/tables/make_tables.py
"""
import functools
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'figures'))
import style  # noqa: E402

MISSING = '--'
IXTLI = 'ixtli_temp05_seed32'
FULL = 'abmil_nodropout'
SELECTOR_EVAL = 'evaluation_selector-ixtli_temp05_seed32'
COHORTS = list(style.COHORTS)
MAIN_TABLE_COHORTS = list(style.ORDER)                   # the public cohorts
NAMES = dict(style.COHORTS)                              # column headers
TITLES = dict(style.COHORTS)                             # block headings
D = style.DEPLOY                       # the deployment budget of the main comparison
ZOOM = style.ZOOMMIL_DEPLOY             # ZoomMIL at that budget
COST_COHORTS = ['tcga_brca_er']
ENCODERS = {'': 'CONCH v1.5', '_virchow2': 'Virchow2', '_hoptimus0': 'H-optimus-0'}
GPU_NAMES = {
    'NVIDIA A100-SXM4-40GB': 'A100', 'NVIDIA A100-PCIE-40GB': 'A100',
    'Quadro RTX 8000': 'RTX 8000', 'Quadro RTX 6000': 'RTX 6000', 'NVIDIA RTX A6000': 'RTX A6000',
    'NVIDIA RTX PRO 6000 Blackwell Server Edition': 'RTX PRO 6000',
}


# ----------------------------------------------------------------------------------------------
# Data access
# ----------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=None)
def load(cohort, run, evaluation='evaluation'):
    return style.metrics(cohort, run, evaluation)


# Attention sampling is its model trained at 64 tiles, ixtli's validation budget, at every budget.
ATS_EVAL = 'evaluation_trained_k64'


def value(cohort, run, strategy, k, metric='auroc', evaluation='evaluation'):
    """Mean and std over the folds of a metric at one budget.

    ``k = None`` keeps every row of the strategy, for the strategies whose budget changes with
    the fold (the HDMIL threshold). Returns ``None`` when the evaluation or the row is missing.
    """
    df = load(cohort, run, evaluation)
    if df.empty:
        return None
    sel = df[df.strategy == strategy]
    if k is not None:
        sel = sel[sel.k == k]
    if len(sel) != 10:
        return None
    return float(sel[metric].mean()), float(sel[metric].std(ddof=1))


def folds(cohort, run, strategy, k, evaluation='evaluation'):
    """Per-fold AUROC of one strategy at one budget, in fold order; ``None`` when missing."""
    df = load(cohort, run, evaluation)
    if df.empty:
        return None
    sel = df[(df.strategy == strategy) & (df.k == k)].sort_values('fold')
    return sel.auroc.to_numpy() if len(sel) == 10 else None


# ----------------------------------------------------------------------------------------------
# Formatting
# ----------------------------------------------------------------------------------------------

def num(x, decimals=3, plus=False):
    """A number in text mode whose minus sign is a mathematical minus rather than a hyphen.

    The digits stay in text mode so that ``\\textbf`` applies to them; a zero that rounds away its
    sign is printed as ``+0.000`` when ``plus`` is set.
    """
    if round(x, decimals) == 0:
        x = 0.0
    s = f'{x:+.{decimals}f}' if plus else f'{x:.{decimals}f}'
    return s.replace('-', '$-$', 1) if s.startswith('-') else s


def signed(x, decimals=3):
    """A number with its sign, through :func:`num`."""
    return num(x, decimals, plus=True)


def fmt(x, std=None, plus=False, bold=False):
    """A number with three decimals, optionally with its std and a sign, in bold if asked."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return MISSING
    s = signed(x) if plus else f'{x:.3f}'
    if std is not None and not np.isnan(std):
        s += f' $\\pm$ {std:.3f}'
    return f'\\textbf{{{s}}}' if bold else s


def fnum(x):
    """A quantity with about three significant digits: 7,064 / 535 / 30.8 / 2.15 / 0.153.

    Whole numbers are printed without decimals (64, 4, 0), so that counts of tiles read as counts.
    """
    if x is None or np.isnan(x):
        return MISSING
    if x >= 1000:
        return f'{x:,.0f}'
    if x == round(x):
        return f'{x:.0f}'
    if x >= 100:
        return f'{x:.0f}'
    if x >= 10:
        return f'{x:.1f}'
    if x >= 1:
        return f'{x:.2f}'
    return f'{x:.3f}'


def fpct(frac):
    """A fraction as a percentage: 100, 73, 7.6, 0.43, 0.03, 0."""
    p = 100 * frac
    if p == 0:
        s = '0'
    elif p >= 10:
        s = f'{p:.0f}'
    elif p >= 1:
        s = f'{p:.1f}'
    else:
        s = f'{p:.2f}'
    return s + '\\,\\%'


def render(rows, ncols, best=(), lower=False, plus=(), std=True, cost=()):
    """Body lines of a tabular from rows of entries.

    ``rows`` holds ``(label, entries)`` tuples, where an entry is ``None`` (missing), a float, a
    ``(mean, std)`` tuple or a string printed as it is; the strings ``'-'`` (a ``\\midrule``) and
    ``'!<heading>'`` (an italic heading spanning the table) separate groups. A ``(label,
    entries, True)`` row is a reference (a selection rule, not a method): it is set after a rule
    at the end of its group and takes no part in the ranking. The columns listed in ``best`` get
    their best value per group in bold (highest, or lowest when ``lower``); those in ``plus`` are
    printed with a sign. ``std`` controls whether the std of a tuple is printed. The columns listed
    in ``cost`` hold quantities printed by :func:`fnum`, the lowest of each group in bold.
    """
    lines, group = [], []

    def flush():
        if not group:
            return
        winners = {}
        ranked = [e for e in group if not e[2]]
        for c in best:
            vals = [(e[1][c][0] if isinstance(e[1][c], tuple) else e[1][c]) for e in ranked]
            vals = [v for v in vals if v is not None and not isinstance(v, str) and not np.isnan(v)]
            if vals:
                winners[c] = min(vals) if lower else max(vals)
        for c in cost:
            vals = [e[1][c] for e in ranked if e[1][c] is not None]
            if vals:
                winners[c] = min(vals)
        ruled = False
        for label, entries, reference in ranked + [e for e in group if e[2]]:
            if reference and not ruled:
                lines.append(f'\\cmidrule(lr){{1-{ncols + 1}}}')
                ruled = True
            cells = []
            for c, e in enumerate(entries):
                if e is None or isinstance(e, str):
                    cells.append(MISSING if e is None else e)
                    continue
                if c in cost:
                    cells.append(f'\\textbf{{{fnum(e)}}}' if not reference and winners.get(c) == e else fnum(e))
                    continue
                m, s = e if isinstance(e, tuple) else (e, None)
                cells.append(fmt(m, s if std else None, plus=c in plus,
                                 bold=not reference and winners.get(c) == m))
            lines.append(' & '.join([label] + cells) + ' \\\\')
        group.clear()

    for row in rows:
        if row == '-':
            flush()
            lines.append('\\midrule')
        elif isinstance(row, str) and row.startswith('!'):
            flush()
            lines.append(f'\\addlinespace\n\\multicolumn{{{ncols + 1}}}{{l}}{{\\textit{{{row[1:]}}}}} \\\\')
        else:
            group.append(row if len(row) == 3 else (*row, False))
    flush()
    return lines


def display(text):
    """The text of a table as printed: the model's name capitalized."""
    return re.sub(r'\bixtli\b', 'Ixtli', text)


def tabular(name, colspec, header, body):
    """Write ``article/tables/<name>.tex`` with a booktabs tabular and report its path."""
    lines = [f'\\begin{{tabular}}{{{colspec}}}', '\\toprule', *header, '\\midrule', *body,
             '\\bottomrule', '\\end{tabular}']
    path = os.path.join(HERE, name if name.endswith('.tex') else name + '.tex')
    with open(path, 'w') as f:
        f.write(display('\n'.join(lines)) + '\n')
    print(f'-> {path}')
    return path


def group_header(groups, first='', width=1, align='c'):
    """Two header lines: group names over ``width`` columns each, with cmidrules, then subnames."""
    top = [first] + [f'\\multicolumn{{{width}}}{{{align}}}{{{g}}}' for g, _ in groups]
    rules = []
    start = 2
    for _ in groups:
        rules.append(f'\\cmidrule(lr){{{start}-{start + width - 1}}}')
        start += width
    sub = [''] + [s for _, subs in groups for s in subs]
    return [' & '.join(top) + ' \\\\', ' '.join(rules), ' & '.join(sub) + ' \\\\']


# ----------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------

def hdmil_tiles(cohort):
    """Mean number of tiles kept per test slide by the HDMIL threshold, from its fold metrics
    (``k`` is the mean of each fold), the ten folds pooled; None if a fold is missing."""
    d = load(cohort, 'hdmil')
    if d.empty:
        return None
    t = d[d.strategy == 'hdmil_threshold']
    return float((t.k * t.slides).sum() / t.slides.sum()) if len(t) == 10 else None


COST_COHORT = 'tcga_brca_er'          # the compute column of the main table is this cohort's


def tflops(method, part='gflops_mean'):
    """Mean TFLOPs per slide of ``COST_COHORT`` of a method of the FLOP count, or of one ``part``
    of it (a column of the count, such as ``aggregator_mean``); None if the method was not counted."""
    f = style.cost(style.FLOPS.format(cohort=COST_COHORT))
    row = f[f.method == method]
    return float(row[part].iloc[0]) / 1000 if len(row) else None


# The citation after the name of a method of Table 1 that comes from a paper, its year only, as
# the author-year citations of the text would not fit in the column.
CITE = {name: f'~\\citeyearpar{{{key}}}' for name, key in [
    ('ZoomMIL', 'thandiackal2022zoommil'), ('HDMIL', 'dong2025hdmil'), ('ADMIL', 'stothers2026admil'),
    ('EAGLE', 'neidlinger2026eagle'),
    ('LRMIL', 'shin2026lrmil'), ('Attention sampling', 'katharopoulos2019ats'), ('ABMIL', 'ilse2018attention'),
    ('CLAM-SB', 'lu2021clam'), ('CLAM-MB', 'lu2021clam'), ('DSMIL', 'li2021dsmil'), ('ACMIL', 'zhang2024acmil'),
    ('TransMIL', 'shao2021transmil'), ('DTFD-MIL', 'zhang2022dtfd')]}


def compute(method):
    """The two compute columns of the main table, as text so that neither is set in bold: the
    TFLOPs per slide of ``COST_COHORT`` of the foundation encoder and of the whole method
    (encoder, thumbnail or low-resolution network, tile selector and aggregator)."""
    encoder, total = tflops(method, 'encoder_mean'), tflops(method)
    return [fnum(encoder), fnum(total)] if total is not None else [MISSING, MISSING]


def main_table():
    key = {}
    COHORTS = MAIN_TABLE_COHORTS                            # the public cohorts
    # The HDMIL threshold keeps a different number of tiles on each cohort (printed; its compute is
    # in the TFLOPs column and the text gives the share of tiles kept).
    hd = [t for t in (hdmil_tiles(c) for c in COHORTS) if t is not None]
    print('HDMIL tiles kept per slide:', ', '.join(f'{t:,.0f}' for t in hd))
    # The selection rules on the full-bag model are references: set after a rule in each group,
    # outside the ranking in bold. The methods of a paper carry its citation.
    rows = [('ixtli (ours)', compute(f'ixtli, k = {D}') + [value(c, IXTLI, 'selector_sample', D) for c in COHORTS]),
            (f'ZoomMIL{CITE["ZoomMIL"]}', compute(ZOOM['flops']) + [value(c, ZOOM['run'], 'zoommil', ZOOM['k'], evaluation=ZOOM['evaluation'])
                                                   for c in COHORTS]),
            (f'HDMIL{CITE["HDMIL"]}',
             compute('HDMIL (its threshold)') + [value(c, 'hdmil', 'hdmil_threshold', None) for c in COHORTS]),
            (f'ADMIL{CITE["ADMIL"]}', compute(f'ADMIL, k = {D}') + [value(c, 'admil', 'admil', D) for c in COHORTS]),
            (f'EAGLE{CITE["EAGLE"]}', compute(f'EAGLE, k = {D}') + [value(c, 'eagle', 'eagle', D) for c in COHORTS]),
            # LRMIL reads every tile of the 10x grid, so it is one value at the compute of that grid.
            (f'LRMIL{CITE["LRMIL"]}', compute('LRMIL proxy (every 10x cell)')
             + [value(c, 'lrmil', 'lrmil_10x', 0) for c in COHORTS]),
            (f'Attention sampling{CITE["Attention sampling"]}', compute(f'attention sampling, k = {D}')
             + [value(c, 'ats', 'ats', D, evaluation=ATS_EVAL) for c in COHORTS]),
            ('Random tiles', compute(f'random or grid, k = {D}') + [value(c, FULL, 'random', D) for c in COHORTS], True),
            ('Regular grid', compute(f'random or grid, k = {D}') + [value(c, FULL, 'grid', D) for c in COHORTS], True),
            ('Hematoxylin top-$k$', compute(f'haematoxylin, k = {D}') + [value(c, FULL, 'hema_topk', D) for c in COHORTS], True),
            ('Oracle attention top-$k$', compute(f'attention oracle, k = {D}')
             + [value(c, FULL, 'attention_topk', D) for c in COHORTS], True)]
    # The full-bag models read the same features, so their encoder passes cost the same and
    # their totals differ only by the compute of the aggregator. The thumbnail CNN encodes no tiles
    # and its compute is its own, so it is set after a rule.
    counted = {run: 'every tile, ABMIL gated' if run == FULL else f'every tile, {head}' for run, head in style.HEADS.items()}
    rows.append('-')
    for run, head in style.HEADS.items():
        label = ('ABMIL' if run == FULL else head) + CITE[head]
        entries = [value(c, run, 'random', 0) for c in COHORTS]
        rows.append((label, compute(counted[run]) + entries))
        if run == FULL:
            key.update({f'full bag ABMIL {c}': e for c, e in zip(COHORTS, entries)})
    rows.append(('Thumbnail CNN', compute('thumbnail CNN') + [value(c, 'thumbnail', 'thumbnail', 0) for c in COHORTS], True))
    key.update({f'ixtli {D} {c}': value(c, IXTLI, 'selector_sample', D) for c in COHORTS})
    blank = [''] * len(COHORTS)
    header = [' & '.join(['', '\\multicolumn{2}{c}{TFLOPs}'] + blank) + ' \\\\', '\\cmidrule(lr){2-3}',
              ' & '.join(['Method', 'Encoder', 'Total'] + [NAMES[c] for c in COHORTS]) + ' \\\\']
    tabular('main', 'lrr' + 'c' * len(COHORTS), header,
            render(rows, len(COHORTS) + 2, best=range(2, len(COHORTS) + 2)))
    print('Key numbers (main.tex):')
    for k, v in key.items():
        print(f'  {k}: {fmt(*v) if v else MISSING}')


def ablation_table():
    ref = style.REFERENCE_T1
    spec = [
        '!Reference',
        ('ixtli-ABMIL, $T = 1$', ref, 'selector_sample'),
        '!Selector',
        ('None (random tiles)', 'ixtli_noselector_seed32', 'random'),
        ('Pool by scores', 'ixtli_poolsel_seed32', 'selector_sample'),
        '!Alignment',
        ('$\\lambda = 0$', 'ixtli_align0_seed32', 'selector_sample'),
        ('$\\lambda = 0.3$', 'ixtli_align03_seed32', 'selector_sample'),
        ('$\\lambda = 3$', 'ixtli_align3_seed32', 'selector_sample'),
        '!Branches',
        ('One, $k = 64$', 'ixtli_kfixed_seed32', 'selector_sample'),
        ('One, drawn $k$', 'ixtli_kdrawn_seed32', 'selector_sample'),
        ('Three, top $= k_{\\max}$', 'ixtli_topmax_seed32', 'selector_sample'),
        '!Relaxation',
        ('Sinkhorn', 'ixtli_sinkhorn_seed32', 'selector_sample'),
        ('Straight-through', 'ixtli_st_seed32', 'selector_sample'),
        ('$\\tau = 0.1$', 'ixtli_tau01_seed32', 'selector_sample'),
        ('$\\tau = 1.0$', 'ixtli_tau10_seed32', 'selector_sample'),
        '!Sampling',
        ('Top-$k$ at test', ref, 'selector_topk'),
        ('$T = 0.5$', 'ixtli_temp05_seed32', 'selector_sample'),
        ('$T = 2$', 'ixtli_temp2_seed32', 'selector_sample'),
        '!Budget',
        ('$k_{\\max} = 16$', 'ixtli_k16_seed32', 'selector_sample'),
        ('$k_{\\max} = 256$', 'ixtli_k256_seed32', 'selector_sample'),
        '!Thumbnail',
        ('512 px', 'ixtli_thumb512_seed32', 'selector_sample'),
        ('2048 px', 'ixtli_thumb2048_seed32', 'selector_sample'),
        '!Head',
        ('ixtli-CLAM-SB', 'ixtli_clust_seed32', 'selector_sample'),
        ('ixtli-CLAM-SB, dropout 0.25', 'ixtli_clamhead_seed32', 'selector_sample'),
        ('ixtli-ABMIL, dropout 0.25', 'ixtli_drop25_seed32', 'selector_sample'),
        ('ixtli-CLAM-MB', 'ixtli_clammb_seed32', 'selector_sample'),
        ('ixtli-DSMIL', 'ixtli_dsmil_seed32', 'selector_sample'),
        ('ixtli-ACMIL', 'ixtli_acmil_seed32', 'selector_sample'),
    ]
    cohort = 'tcga_brca_er'
    base = {k: value(cohort, ref, 'selector_sample', k) for k in (D, 4)}
    rows = []
    for item in spec:
        if isinstance(item, str):
            rows.append(item)
            continue
        label, run, strategy = item
        entries = []
        for k in (D, 4):
            v = value(cohort, run, strategy, k)
            # The reference row carries no difference to itself.
            if (run, strategy) == (ref, 'selector_sample'):
                entries += [v, '']
            else:
                entries += [v, None if v is None else v[0] - base[k][0]]
        rows.append((label, entries))
    header = group_header([(f'{D} tiles', ['AUROC', '$\\Delta$']), ('4 tiles', ['AUROC', '$\\Delta$'])],
                          first='Variant', width=2)
    # Every variant is read against the reference, so no value is set in bold. The groups are
    # split into two tabulars set side by side, so that the table spans both columns at half
    # the height.
    body = render(rows, 4, plus=(1, 3), std=False)
    cut = next(i for i, line in enumerate(body) if 'textit{Sampling}' in line)
    halves = [body[:cut], body[cut:]]
    blocks = []
    for half in halves:
        lines = ['\\begin{tabular}[t]{lcccc}', '\\toprule', *header, '\\midrule', *half,
                 '\\bottomrule', '\\end{tabular}']
        blocks.append('\n'.join(lines))
    path = os.path.join(HERE, 'ablation.tex')
    with open(path, 'w') as f:
        f.write(display('\\hfill\n'.join(blocks)) + '\n')
    print(f'-> {path}')


def ablation_star_table():
    spec = [('Reference ($T = 1$)', style.REFERENCE_T1, 'selector_sample'),
            ('$T = 0.5$ (ixtli)', 'ixtli_temp05_seed32', 'selector_sample'),
            ('No selector (random tiles)', 'ixtli_noselector_seed32', 'random'),
            ('No alignment ($\\lambda = 0$)', 'ixtli_align0_seed32', 'selector_sample'),
            ('One branch, $k = 64$', 'ixtli_kfixed_seed32', 'selector_sample'),
            ('One branch, drawn $k$', 'ixtli_kdrawn_seed32', 'selector_sample'),
            ('Top branch, 64 tiles', 'ixtli_topmax_seed32', 'selector_sample'),
            ('Top-$k$ at test', style.REFERENCE_T1, 'selector_topk')]
    rows = []
    for label, run, strategy in spec:
        entries = [value(c, run, strategy, k) for c in COHORTS for k in (D, 4)]
        rows.append((label, entries))
    header = group_header([(name, [str(D), '4']) for name in style.COHORTS.values()], first='Variant', width=2)
    n = 2 * len(COHORTS)
    tabular('ablation_star', 'l' + 'cc' * len(COHORTS), header, render(rows, n, best=range(n), std=False))


# The component ablation at the recipe's temperature, T = 0.5, on TCGA-BRCA ER: each variant removes
# components from ixtli, as (run, strategy, trained selector, Gumbel noise in training, Gumbel noise
# at test, multi-budget training, alignment loss); without the multi-budget training a single
# budget drawn on [4, 64] is trained.
COMPONENTS = [
    ('ixtli_noselector_seed32', 'random', False, False, False, True, False),
    ('ixtli_nonoise_temp05_seed32', 'selector_topk', True, False, False, True, True),
    ('ixtli_nonoise_temp05_seed32', 'selector_sample', True, False, True, True, True),
    (IXTLI, 'selector_topk', True, True, False, True, True),
    ('ixtli_kdrawn_temp05_seed32', 'selector_sample', True, True, True, False, False),
    ('ixtli_kdrawn_align_temp05_seed32', 'selector_sample', True, True, True, False, True),
    ('ixtli_align0_temp05_seed32', 'selector_sample', True, True, True, True, False),
    (IXTLI, 'selector_sample', True, True, True, True, True),
]


def ablation_components_table():
    from scipy.stats import wilcoxon
    cohort, budgets = 'tcga_brca_er', (D, 64)
    ref = {k: folds(cohort, IXTLI, 'selector_sample', k) for k in budgets}
    lines = []
    for run, strategy, *kept in COMPONENTS:
        full = (run, strategy) == (IXTLI, 'selector_sample')
        cells = ['$\\checkmark$' if c else '' for c in kept]
        for k in budgets:
            f = folds(cohort, run, strategy, k)
            text = num(float(np.mean(f)))
            if not full and wilcoxon(f, ref[k]).pvalue < 0.05:
                text += '*'
            cells.append(f'\\textbf{{{text}}}' if full else text)
        if full:
            lines.append('\\midrule')
        lines.append(' & '.join(cells) + ' \\\\')
    header = ['Trained & \\multicolumn{2}{c}{Gumbel noise} & Multi-budget & Alignment & \\multicolumn{2}{c}{AUROC} \\\\',
              '\\cmidrule(lr){2-3} \\cmidrule(lr){6-7}',
              f'selector & training & test & training & loss & {D} tiles & 64 tiles \\\\']
    tabular('ablation_components', 'c' * 7, header, lines)


def ablation_main_table():
    """The main ablations on every cohort at 4 tiles, as differences to the reference (T = 1)."""
    ref = style.REFERENCE_T1
    spec = [('$T = 0.5$ (ixtli)', 'ixtli_temp05_seed32', 'selector_sample'),
            ('No selector', 'ixtli_noselector_seed32', 'random'),
            ('No alignment', 'ixtli_align0_seed32', 'selector_sample'),
            ('One branch, $k = 64$', 'ixtli_kfixed_seed32', 'selector_sample'),
            ('One branch, drawn $k$', 'ixtli_kdrawn_seed32', 'selector_sample'),
            ('Top branch, 64 tiles', 'ixtli_topmax_seed32', 'selector_sample'),
            ('Top-$k$ at test', ref, 'selector_topk')]
    base = [value(c, ref, 'selector_sample', 4) for c in COHORTS]
    rows = [('Reference ($T = 1$)', [b[0] if b else None for b in base]), '-']
    for label, run, strategy in spec:
        entries = []
        for c, b in zip(COHORTS, base):
            v = value(c, run, strategy, 4)
            entries.append(None if v is None or b is None else v[0] - b[0])
        rows.append((label, entries))
    names = {'tcga_brca_er': 'TCGA-\\\\BRCA ER', 'ubc_ocean': 'UBC-\\\\OCEAN',
             'tcga_rcc': 'TCGA-\\\\RCC', 'camelyon17': 'CAME-\\\\LYON17'}
    cells = [f'\\begin{{tabular}}[b]{{@{{}}c@{{}}}}{names[c]}\\end{{tabular}}' for c in COHORTS]
    header = [' & '.join(['Variant'] + cells) + ' \\\\']
    n = len(COHORTS)
    body = render(rows[:1], n, std=False) + ['\\midrule'] + render(rows[2:], n, plus=range(n), std=False)
    tabular('ablation_main', 'l' + 'c' * n, header, body)


def efficiency_table():
    # (label, name in counts, name in flops, name in time_summary, training spec)
    methods = [
        ('Full bag (ABMIL)', 'every tile (full-bag MIL)', 'every tile, ABMIL gated', 'every tile', ('run', FULL)),
        (f'ixtli, $k = {D}$', f'ixtli, k = {D}', f'ixtli, k = {D}', f'ixtli k = {D}', ('run', IXTLI)),
        ('ixtli, $k = 4$', 'ixtli, k = 4', 'ixtli, k = 4', 'ixtli k = 4', ('run', IXTLI)),
        (f'Random tiles, $k = {D}$', f'random or grid, k = {D}', f'random or grid, k = {D}', f'random k = {D}',
         ('run', FULL)),
        (f'Attention sampling, $k = {D}$', f'attention sampling, k = {D}', f'attention sampling, k = {D}',
         f'attention sampling k = {D}', ('ats', 64)),
        ('Attention sampling, $k = 4$', 'attention sampling, k = 4', 'attention sampling, k = 4',
         'attention sampling k = 4', ('ats', 64)),
        (f'ZoomMIL, {D} tiles', ZOOM['flops'], ZOOM['flops'], ZOOM['time'], ('run', ZOOM['run'])),
        ('ZoomMIL, 16 tiles', 'ZoomMIL, k = 4', 'ZoomMIL, k = 4', 'ZoomMIL k = 4', ('run', 'zoommil_k4')),
        ('HDMIL', 'HDMIL (its threshold)', 'HDMIL (its threshold)', 'HDMIL', ('run', 'hdmil')),
        (f'ADMIL, $k = {D}$', f'ADMIL, k = {D}', f'ADMIL, k = {D}', f'ADMIL k = {D}', ('admil', D)),
        ('ADMIL, $k = 4$', 'ADMIL, k = 4', 'ADMIL, k = 4', 'ADMIL k = 4', ('admil', 4)),
        (f'EAGLE, $k = {D}$', f'EAGLE, k = {D}', f'EAGLE, k = {D}', f'EAGLE k = {D}', ('eagle', D)),
        # the 10x student of the main table; a time is a dash until 'LRMIL 10x' is in the time
        # summary for that device
        ('LRMIL', 'LRMIL proxy (every 10x cell)', 'LRMIL proxy (every 10x cell)', 'LRMIL 10x', ('run', 'lrmil')),
        ('Thumbnail CNN', 'thumbnail CNN', 'thumbnail CNN', 'thumbnail CNN', ('run', 'thumbnail')),
    ]
    # what a method chooses its tiles from; a dash for the methods that choose none
    seen = {'Full bag (ABMIL)': MISSING, f'Random tiles, $k = {D}$': 'no input',
            f'ZoomMIL, {D} tiles': '5$\\times$ tiles', 'ZoomMIL, 16 tiles': '5$\\times$ tiles',
            'HDMIL': '1.25$\\times$ tiles',
            f'ADMIL, $k = {D}$': '20$\\times$ tiles', 'ADMIL, $k = 4$': '20$\\times$ tiles',
            f'EAGLE, $k = {D}$': '20$\\times$ tiles',
            'LRMIL': MISSING, 'Thumbnail CNN': MISSING}
    # the timing at the deployment budget, or the first timing until it exists: the methods of the
    # deployment budget then show their time at 64 tiles, marked with a dagger
    time = style.cost(style.TIME_SUMMARY if TIMED else 'time_summary')
    lines = []
    for label, m_counts, m_flops, m_time, _train in methods:
        cells = [label, seen.get(label, 'the thumbnail')]
        mark = '' if TIMED or untimed(m_time) == m_time else '$^\\dagger$'
        m_time = untimed(m_time)
        for cohort in COST_COHORTS:
            counts = style.cost(style.FLOPS.format(cohort=cohort).replace('_flops', '_counts'))
            flops = style.cost(style.FLOPS.format(cohort=cohort))
            c = counts[counts.method == m_counts]
            f = flops[flops.method == m_flops]
            t = time[(time.cohort == cohort) & (time.method == m_time)]
            gpu = t[t.device == 'cuda']
            cpu = t[t.device == 'cpu']
            passes = fnum(float(c.passes_mean.iloc[0])) if len(c) else MISSING
            cells += [passes,
                      fnum(float(f.gflops_mean.iloc[0]) / 1000) if len(f) else MISSING,
                      fnum(float(gpu.total_s_median.iloc[0])) + mark if len(gpu) else MISSING,
                      fnum(float(cpu.total_s_median.iloc[0])) + mark if len(cpu) else MISSING]
        lines.append(' & '.join(cells) + ' \\\\')
    subs = ['Passes', 'TFLOPs', 'GPU s', 'CPU s']
    width = len(subs)
    header = group_header([(style.COHORTS[c], subs) for c in COST_COHORTS], first='Method', width=width)
    # The column of what a method chooses from sits between the method and the groups,
    # so every group moves one column to the right.
    rules = ' '.join(f'\\cmidrule(lr){{{3 + i * width}-{2 + (i + 1) * width}}}' for i in range(len(COST_COHORTS)))
    header = [header[0].replace('Method & ', 'Method & Chooses & ', 1), rules,
              header[2].replace(' & ', ' & from & ', 1)]
    tabular('efficiency', 'll' + 'r' * width * len(COST_COHORTS), header, lines)


# Whether the timing at the deployment budget is complete; until it is, the time tables are those
# of 64 tiles, the budget of the first timing.
TIMED = style.TIMED_AT_DEPLOY and os.path.exists(os.path.join(style.ROOT, 'cost', style.TIME_SUMMARY + '.csv'))
TD = D if TIMED else 64
ZOOM_TIME = ZOOM['time'] if TIMED else 'ZoomMIL k = 16'


def untimed(name):
    """The method of the first timing that stands for ``name`` until the deployment budget is timed."""
    if TIMED:
        return name
    return ZOOM_TIME if name == ZOOM['time'] else name.replace(f'k = {D}', f'k = {TD}')


TIME_METHODS = [('Full bag (ABMIL)', 'every tile'), ('HDMIL', 'HDMIL'),
                (f'ADMIL, $k = {TD}$', f'ADMIL k = {TD}'), ('ADMIL, $k = 4$', 'ADMIL k = 4'),
                (f'EAGLE, $k = {TD}$', f'EAGLE k = {TD}'),
                (f'ZoomMIL, {TD} tiles', ZOOM_TIME), ('ZoomMIL, 16 tiles', 'ZoomMIL k = 4'),
                (f'Random tiles, $k = {TD}$', f'random k = {TD}'),
                (f'Attention sampling, $k = {TD}$', f'attention sampling k = {TD}'),
                ('Attention sampling, $k = 4$', 'attention sampling k = 4'),
                (f'ixtli, $k = {TD}$', f'ixtli k = {TD}'), ('ixtli, $k = 4$', 'ixtli k = 4'),
                ('Thumbnail CNN', 'thumbnail CNN')]
STAGES = [('Open', 'open_s'), ('Thumbnail', 'thumbnail_s'), ('Low-res view', 'low_res_s'),
          ('Selector', 'selector_s'), ('Tile read', 'tile_read_s'), ('Encoder', 'encoder_s'),
          ('Aggregator', 'aggregator_s'), ('Total', 'total_s')]


def time_stages_table():
    """Median seconds per stage and per slide of every method on the GPU, one block per cohort."""
    lines = []
    for cohort in COST_COHORTS:
        # the methods that do not depend on the budget from the first timing, the others from the
        # timing at the deployment budget
        parts = [style.cost(f'time_{cohort}')]
        deploy = os.path.join(style.ROOT, 'cost', f'time_{cohort}_deploy{D}.csv')
        if TIMED and os.path.exists(deploy):
            parts.append(pd.read_csv(deploy))
        t = pd.concat(parts)
        t = t[t.device == 'cuda']
        lines.append('\\addlinespace')
        lines.append(f'\\multicolumn{{{len(STAGES) + 1}}}{{l}}{{\\textit{{{style.COHORTS[cohort]}, '
                     f'{t.slide_id.nunique()} slides}}}} \\\\')
        for label, method in TIME_METHODS:
            rows = t[t.method == method]
            if rows.empty:
                continue
            cells = [label] + [fnum(float(rows[col].median())) for _, col in STAGES]
            lines.append(' & '.join(cells) + ' \\\\')
    header = [' & '.join(['Method'] + [s for s, _ in STAGES]) + ' \\\\']
    tabular('time_stages', 'l' + 'r' * len(STAGES), header, lines)


def segmentation_table():
    """Median seconds of the tissue segmentation and the tiling per slide, GPU and CPU."""
    stages = [('Open', 'open_s'), ('Thumbnail', 'thumbnail_s'), ('Segmentation', 'segmentation_s'),
              ('Tiling', 'tiling_s'), ('Total', 'total_s')]
    lines = []
    for cohort in COST_COHORTS:
        path = os.path.join(style.ROOT, 'cost', f'segmentation_{cohort}.csv')
        if not os.path.exists(path):
            continue
        s = pd.read_csv(path)
        for device, name in (('cuda', 'A100'), ('cpu', '3 CPU cores')):
            rows = s[s.device == device]
            if rows.empty:
                continue
            cells = [style.COHORTS[cohort], name, str(len(rows)), fnum(float(rows.n_tiles.median()))]
            cells += [fnum(float(rows[col].median())) for _, col in stages]
            lines.append(' & '.join(cells) + ' \\\\')
    header = [' & '.join(['Cohort', 'Device', 'Slides', 'Tiles'] + [s for s, _ in stages]) + ' \\\\']
    tabular('segmentation', 'llrr' + 'r' * len(stages), header, lines)


def symmetric_table():
    """CLAM-SB's instance loss inside ixtli (trained with its own selector) against the full-bag
    CLAM-SB given ixtli's selector without retraining, both at T = 1, with the full-bag CLAM-SB on
    random tiles and with every tile, and ixtli's gated-attention head, per cohort."""
    cols = [('clam', 'evaluation', 'random', 0),
            ('clam', 'evaluation', 'random', D), ('clam', 'evaluation', 'random', 4),
            ('clam', 'evaluation_selector-ixtli_seed32', 'selector_sample', D),
            ('clam', 'evaluation_selector-ixtli_seed32', 'selector_sample', 4),
            ('ixtli_clust_seed32', 'evaluation', 'selector_sample', D),
            ('ixtli_clust_seed32', 'evaluation', 'selector_sample', 4),
            ('ixtli_seed32', 'evaluation', 'selector_sample', D),
            ('ixtli_seed32', 'evaluation', 'selector_sample', 4)]
    lines = []
    for c in COHORTS:
        vals = []
        for run, evaluation, strategy, k in cols:
            v = value(c, run, strategy, k, evaluation=evaluation)
            vals.append(v)
        cells = [style.COHORTS[c]]
        for j, v in enumerate(vals):
            # bold the higher of the crossed (3, 4) and the symmetric (5, 6) model at each budget
            pair = {3: 5, 4: 6, 5: 3, 6: 4}.get(j)
            bold = pair is not None and v is not None and vals[pair] is not None and v[0] > vals[pair][0]
            cells.append(fmt(None if v is None else v[0], None if v is None else v[1], bold=bold))
        lines.append(' & '.join(cells) + ' \\\\')
    groups = [('CLAM-SB', 1), ('CLAM-SB, random', 2), ('CLAM-SB + selector', 2),
              ('ixtli-CLAM-SB', 2), ('ixtli-ABMIL', 2)]
    top, rules, start = ['Cohort'], [], 2
    for g, w in groups:
        top.append(f'\\multicolumn{{{w}}}{{c}}{{{g}}}')
        rules.append(f'\\cmidrule(lr){{{start}-{start + w - 1}}}')
        start += w
    sub = ['', 'all'] + [str(D), '4'] * 4
    header = [' & '.join(top) + ' \\\\', ' '.join(rules), ' & '.join(sub) + ' \\\\']
    tabular('symmetric', 'l' + 'c' * 9, header, lines)


def encoders_table():
    """The full bag, ixtli and random tiles with the three tile encoders on every cohort, one
    block per cohort and one row per encoder."""
    spec = [('Full bag (ABMIL)', FULL, 'random', 0),
            (f'ixtli, $k = {D}$', IXTLI, 'selector_sample', D),
            ('ixtli, $k = 4$', IXTLI, 'selector_sample', 4),
            (f'Random tiles, $k = {D}$', FULL, 'random', D),
            ('Random tiles, $k = 4$', FULL, 'random', 4)]
    rows = []
    for c in COHORTS:
        rows.append('!' + style.COHORTS[c])
        for suffix, encoder in ENCODERS.items():
            rows.append((encoder, [value(f'{c}{suffix}', run, strategy, k) for _, run, strategy, k in spec]))
    header = [' & '.join(['Encoder'] + [label for label, *_ in spec]) + ' \\\\']
    tabular('encoders', 'l' + 'c' * len(spec), header, render(rows, len(spec)))


CLAIMS = [
    (f'ixtli at {D} tiles vs ABMIL, every tile', f'vs full bag (ABMIL), {D}'),
    (f'ixtli at {D} tiles vs CLAM-SB, every tile', f'vs full bag (CLAM-SB), {D}'),
    (f'ixtli at {D} tiles vs random tiles, ABMIL at {D} tiles', f'vs random, {D}'),
    (f'ixtli at {D} tiles vs attention oracle, ABMIL at {D} tiles', f'vs oracle attention top-$k$, {D}'),
    (f'ixtli at {D} tiles vs attention sampling at {D} tiles', f'vs attention sampling, {D}'),
    # ZoomMIL at the deployment budget: its model of k = 16 zoomed into k = 64 tiles per level
    (f'ixtli at {D} tiles vs ZoomMIL k = 16 at {D} tiles', f'vs ZoomMIL, {D}'),
    (f'ixtli at {D} tiles vs HDMIL, its threshold', 'vs HDMIL'),
    (f'ixtli at {D} tiles vs HDMIL, top k (our modification) at {D} tiles', f'vs HDMIL top-$k$, {D}'),
    (f'ixtli at {D} tiles vs ADMIL at {D} tiles', f'vs ADMIL, {D}'),
    (f'ixtli at {D} tiles vs EAGLE at {D} tiles', f'vs EAGLE, {D}'),
    ('ixtli at 16 tiles vs ZoomMIL k = 4 at 16 tiles', 'vs ZoomMIL, 16'),
    ('ixtli at 4 tiles vs random tiles, ABMIL at 4 tiles', 'vs random, 4'),
    ('ixtli at 4 tiles vs attention oracle, ABMIL at 4 tiles', 'vs oracle attention top-$k$, 4'),
    ('ixtli at 4 tiles vs attention sampling at 4 tiles', 'vs attention sampling, 4'),
    ('ixtli at 4 tiles vs ADMIL at 4 tiles', 'vs ADMIL, 4'),
    ('ixtli at 4 tiles vs EAGLE at 4 tiles', 'vs EAGLE, 4'),
]


# The paired tests fill more than a page on every cohort: the ER cohort in one table, the others
# in a second one, with the same columns.
TEST_TABLES = {'tests': ['tcga_brca_er'], 'tests_more': ['ubc_ocean', 'tcga_rcc', 'camelyon17']}


def tests_table():
    tests = {c: style.stats(c, 'tests') for c in MAIN_TABLE_COHORTS}

    def pval(p):
        return '$< 0.001$' if p < 0.001 else f'{p:.3f}'

    for name, cohorts in TEST_TABLES.items():
        tests_table_part(name, cohorts, tests, pval)


def tests_table_part(name, cohorts, tests, pval):
    lines = []
    for c in cohorts:
        lines.append('\\addlinespace')
        lines.append(f'\\multicolumn{{6}}{{l}}{{\\textit{{{TITLES[c]}}}}} \\\\')
        for claim, label in CLAIMS:
            row = tests[c][tests[c].claim == claim]
            if not len(row):
                continue
            r = row.iloc[0]
            diff = signed(r.auroc_diff_pooled)
            if r.p_bootstrap_holm < 0.05:
                diff = f'\\textbf{{{diff}}}'
            lines.append(' & '.join([label, diff, f'[{num(r.diff_ci_low)}, {num(r.diff_ci_high)}]',
                                     f'{int(r.folds_ixtli_better)}/10', pval(r.p_bootstrap_holm),
                                     pval(r.p_wilcoxon_holm)]) + ' \\\\')
    header = [' & '.join(['ixtli \\ldots', '$\\Delta$ AUROC', '95\\% interval', 'Folds',
                          '$p$ bootstrap', '$p$ Wilcoxon']) + ' \\\\']
    tabular(name, 'lrcrrr', header, lines)


def calibration_table():
    rows_by = {c: style.stats(c, 'rows') for c in COHORTS}
    spec = [('Full bag (ABMIL)', 'ABMIL, every tile', 'all', False),
            (f'ixtli, $k = {D}$', 'ixtli', str(D), False), ('ixtli, $k = 4$', 'ixtli', '4', False),
            (f'ADMIL, $k = {D}$', 'ADMIL', str(D), False), ('ADMIL, $k = 4$', 'ADMIL', '4', False),
            (f'EAGLE, $k = {D}$', 'EAGLE', str(D), False), ('EAGLE, $k = 4$', 'EAGLE', '4', False),
            (f'Random tiles, $k = {D}$', 'random tiles, ABMIL', str(D), True),
            ('Random tiles, $k = 4$', 'random tiles, ABMIL', '4', True),
            (f'Oracle attention top-$k$, $k = {D}$', 'attention oracle, ABMIL', str(D), True),
            ('Oracle attention top-$k$, $k = 4$', 'attention oracle, ABMIL', '4', True),
            (f'Attention sampling, $k = {D}$', 'attention sampling', str(D), True),
            ('Attention sampling, $k = 4$', 'attention sampling', '4', True)]
    rows = []
    for label, method, tiles, reference in spec:
        entries = []
        for c in COHORTS:
            r = rows_by[c]
            row = r[(r.method == method) & (r.tiles.astype(str) == tiles)]
            entries += [float(row.ece.iloc[0]), float(row.brier.iloc[0])] if len(row) else [None, None]
        rows.append((label, entries, reference))
    header = group_header([(name, ['ECE', 'Brier']) for name in style.COHORTS.values()], first='Method', width=2)
    # The Brier score is the measure compared; the binned ECE describes and is not ranked.
    n = 2 * len(COHORTS)
    tabular('calibration', 'l' + 'cc' * len(COHORTS), header, render(rows, n, best=range(1, n, 2), lower=True))


def interval(row, key, digits=2, ci=('ci_low', 'ci_high')):
    """``value [low, high]`` of one metric of a stats row; the AUROC's interval has its own columns."""
    lo, hi = (f'{key}_ci_low', f'{key}_ci_high') if ci is None else ci
    v, a, b = float(row[key]), float(row[lo]), float(row[hi])
    if np.isnan(v):
        return MISSING
    return f'{v:.{digits}f} [{a:.{digits}f}, {b:.{digits}f}]'


LONG_SPEC = [('Full bag (ABMIL)', 'ABMIL, every tile', 'all'), (f'ixtli, $k = {D}$', 'ixtli', str(D)),
             ('ixtli, $k = 4$', 'ixtli', '4'), (f'Random tiles, $k = {D}$', 'random tiles, ABMIL', str(D)),
             ('Random tiles, $k = 4$', 'random tiles, ABMIL', '4'),
             (f'Attention sampling, $k = {D}$', 'attention sampling', str(D)),
             ('Attention sampling, $k = 4$', 'attention sampling', '4'),
             (f'ADMIL, $k = {D}$', 'ADMIL', str(D)), ('ADMIL, $k = 4$', 'ADMIL', '4'),
            (f'EAGLE, $k = {D}$', 'EAGLE', str(D)), ('EAGLE, $k = 4$', 'EAGLE', '4')]


def intervals_table():
    """Every metric of the pooled predictions with its 95% patient-bootstrap interval."""
    lines = []
    for c in COHORTS:
        r = style.stats(c, 'rows')
        lines.append('\\addlinespace')
        lines.append(f'\\multicolumn{{6}}{{l}}{{\\textit{{{style.COHORTS[c]}}}}} \\\\')
        for label, method, tiles in LONG_SPEC:
            row = r[(r.method == method) & (r.tiles.astype(str) == tiles)]
            if not len(row):
                continue
            row = row.iloc[0]
            cells = [label, interval(row, 'auroc_pooled'), interval(row, 'brier', ci=None), f'{float(row.ece):.2f}',
                     interval(row, 'balanced_accuracy', ci=None), interval(row, 'mcc', ci=None)]
            lines.append(' & '.join(cells) + ' \\\\')
    header = [' & '.join(['Method', 'AUROC', 'Brier', 'ECE', 'Bal.\\ acc.', 'MCC']) + ' \\\\']
    tabular('intervals', 'lccccc', header, lines)


def perclass_table():
    """One-vs-rest AUROC of every class with its interval, on the multi-class cohorts."""
    import yaml
    spec = [('Full bag (ABMIL)', 'ABMIL, every tile', 'all'), (f'ixtli, $k = {D}$', 'ixtli', str(D)),
            ('ixtli, $k = 4$', 'ixtli', '4'), ('Random tiles, $k = 4$', 'random tiles, ABMIL', '4')]
    width = 5
    lines = []
    for c in ('ubc_ocean', 'tcga_rcc'):
        with open(os.path.join(HERE, '..', '..', 'cohorts', c, 'cohort.yaml')) as fh:
            names = yaml.safe_load(fh)['classes']
        pc = style.stats(c, 'perclass')
        sizes = pc[(pc.method == 'ABMIL, every tile') & (pc.tiles.astype(str) == 'all')].set_index('class').slides
        lines.append('\\addlinespace')
        cells = [f'\\textit{{{style.COHORTS[c]}}}'] + [f'{n} ({int(sizes.get(i, 0))})' for i, n in enumerate(names)]
        lines.append(' & '.join(cells + [''] * (width - len(names))) + ' \\\\')
        for label, method, tiles in spec:
            d = pc[(pc.method == method) & (pc.tiles.astype(str) == tiles)].set_index('class')
            cells = [label]
            for i in range(len(names)):
                cells.append(f'{d.auroc[i]:.3f} [{d.ci_low[i]:.2f}, {d.ci_high[i]:.2f}]' if i in d.index else MISSING)
            lines.append(' & '.join(cells + [''] * (width - len(names))) + ' \\\\')
    header = [' & '.join(['Method'] + ['\\multicolumn{5}{c}{One-vs-rest AUROC by class (slides)}']) + ' \\\\']
    tabular('perclass', 'l' + 'c' * width, header, lines)


def subgroups_table():
    """AUROC by center of origin with its interval, on TCGA-BRCA ER and CAMELYON17."""
    spec = [('ABMIL, every tile', 'all'), ('ixtli', str(D)), ('ixtli', '4'), ('random tiles, ABMIL', '4')]
    lines = []
    for c, title in (('tcga_brca_er', 'TCGA-BRCA ER, tissue source site'), ('camelyon17', 'CAMELYON17, center')):
        sg = style.stats(c, 'subgroups')
        lines.append('\\addlinespace')
        lines.append(f'\\multicolumn{{6}}{{l}}{{\\textit{{{title}}}}} \\\\')
        for center, g in sg.groupby('centre', sort=False):
            first = g.iloc[0]
            cells = [str(center), f'{int(first.slides)} ({int(first.positives)})']
            for method, tiles in spec:
                r = g[(g.method == method) & (g.tiles.astype(str) == tiles)]
                cells.append(f'{r.auroc.iloc[0]:.3f} [{r.ci_low.iloc[0]:.2f}, {r.ci_high.iloc[0]:.2f}]' if len(r) else MISSING)
            lines.append(' & '.join(cells) + ' \\\\')
    header = [' & '.join(['Center', 'Slides (pos.)', 'Full bag (ABMIL)', f'ixtli, $k = {D}$', 'ixtli, $k = 4$',
                          'Random, $k = 4$']) + ' \\\\']
    tabular('subgroups', 'lrcccc', header, lines)


def a7_table():
    cohort = 'tcga_brca_er'
    # (label, run, (random, own attention, ixtli's selector) as (evaluation, strategy))
    spec = [
        ('CLAM-SB, full bag', 'clam',
         [('evaluation', 'random'), ('evaluation', 'attention_topk'), (SELECTOR_EVAL, 'selector_sample')]),
        ('ABMIL, full bag', FULL,
         [('evaluation', 'random'), ('evaluation', 'attention_topk'), (SELECTOR_EVAL, 'selector_sample')]),
        ("ixtli's head (trained with the selector)", IXTLI,
         [('evaluation', 'random'), ('evaluation', 'attention_sample'), ('evaluation', 'selector_sample')]),
    ]
    rows = []
    for label, run, sources in spec:
        entries = [value(cohort, run, strategy, k, evaluation=ev) for k in (D, 4) for ev, strategy in sources]
        rows.append((label, entries))
    subs = ['Random', 'Own attention', "ixtli's selector"]
    header = group_header([(f'{D} tiles', subs), ('4 tiles', subs)], first='Classifier', width=3)
    tabular('a7', 'l' + 'ccc' * 2, header, render(rows, 6, best=range(6)))

    rows = []
    for run, head in style.HEADS.items():
        entries = []
        for c in COST_COHORTS:
            for k in (D, 4):
                entries += [value(c, run, 'random', k),
                            value(c, run, 'selector_sample', k, evaluation=SELECTOR_EVAL)]
        rows.append((head, entries))
    subs = [f'Random {D}', f'Selector {D}', 'Random 4', 'Selector 4']
    header = group_header([(style.COHORTS[c], subs) for c in COST_COHORTS], first='Full-bag head', width=4)
    tabular('a7_extended', 'l' + 'cccc' * 2, header, render(rows, 8))


def balacc_mcc_table():
    """Balanced accuracy and MCC of the pooled test predictions, averaged over the draws."""
    rows_by = {c: style.stats(c, 'rows') for c in COHORTS}
    spec = [('Full bag (ABMIL)', 'ABMIL, every tile', 'all', False), ('ixtli, every tile', 'ixtli', 'all', False),
            (f'ixtli, $k = {D}$', 'ixtli', str(D), False), ('ixtli, $k = 4$', 'ixtli', '4', False),
            (f'ADMIL, $k = {D}$', 'ADMIL', str(D), False), ('ADMIL, $k = 4$', 'ADMIL', '4', False),
            (f'EAGLE, $k = {D}$', 'EAGLE', str(D), False), ('EAGLE, $k = 4$', 'EAGLE', '4', False),
            (f'Random tiles, $k = {D}$', 'random tiles, ABMIL', str(D), True),
            ('Random tiles, $k = 4$', 'random tiles, ABMIL', '4', True),
            (f'Oracle attention top-$k$, $k = {D}$', 'attention oracle, ABMIL', str(D), True),
            ('Oracle attention top-$k$, $k = 4$', 'attention oracle, ABMIL', '4', True),
            (f'Attention sampling, $k = {D}$', 'attention sampling', str(D), True),
            ('Attention sampling, $k = 4$', 'attention sampling', '4', True)]
    rows = []
    for label, method, tiles, reference in spec:
        entries = []
        for c in COHORTS:
            r = rows_by[c]
            row = r[(r.method == method) & (r.tiles.astype(str) == tiles)]
            entries += ([float(row.balanced_accuracy.iloc[0]), float(row.mcc.iloc[0])] if len(row) else [None, None])
        rows.append((label, entries, reference))
    header = group_header([(name, ['Bal. acc.', 'MCC']) for name in style.COHORTS.values()], first='Method', width=2)
    n = 2 * len(COHORTS)
    tabular('balacc_mcc', 'l' + 'cc' * len(COHORTS), header, render(rows, n, best=range(n)))


def smallest_k_table():
    lines = []
    for name in ('ixtli', 'random', 'hema', 'oracle'):
        run, strategy = style.CURVES[name]
        cells = [style.METHODS[name]['label']]
        for c in COHORTS:
            full = style.full_bag(c)[0]
            cv = style.curve(load(c, run), strategy)
            cv = cv[cv.k > 0]
            for frac in (0.95, 0.99):
                hit = cv[cv['mean'] >= frac * full]
                cells.append(str(int(hit.k.min())) if len(hit) else 'all')
        lines.append(' & '.join(cells) + ' \\\\')
    header = group_header([(name, ['95\\,\\%', '99\\,\\%']) for name in style.COHORTS.values()],
                          first='Selection', width=2)
    tabular('smallest_k', 'l' + 'cc' * len(COHORTS), header, lines)


def gpu_hours_table():
    hours = style.cost('training_gpu_hours')
    for extra in ('training_gpu_hours_admil', 'training_gpu_hours_ats', 'training_gpu_hours_eagle'):
        try:
            hours = pd.concat([hours, style.cost(extra)])
        except FileNotFoundError:
            pass
    runs = [('ixtli', IXTLI), *[(h, r) for r, h in style.HEADS.items()],
            ('ZoomMIL, $k = 16$', 'zoommil_k16'), ('ZoomMIL, $k = 4$', 'zoommil_k4'), ('HDMIL', 'hdmil'),
            ('ADMIL, teacher, PriorNet, scores and students', 'admil'),
            ('EAGLE, CTransPath on every tile, CHIEF and MLPs', 'eagle'),
            ('Attention sampling, trained at 64 tiles', 'ats')]
    lines = []
    for label, run in runs:
        cells = [label]
        for c in COST_COHORTS:
            row = hours[(hours.cohort == c) & (hours.run == run)]
            if not len(row) or row.train_gpu_hours.iloc[0] == 0:
                cells += [MISSING, MISSING]
                continue
            gpus = ' / '.join(dict.fromkeys(GPU_NAMES.get(g.strip(), g.strip()) for g in str(row.gpus.iloc[0]).split(';')))
            cells += [f'{row.train_gpu_hours.iloc[0]:.2f}', gpus]
        lines.append(' & '.join(cells) + ' \\\\')
    header = group_header([(style.COHORTS[c], ['GPU-hours', 'GPU']) for c in COST_COHORTS], first='Model', width=2)
    tabular('gpu_hours', 'l' + 'rl' * 2, header, lines)


def operating_table():
    """Sensitivity and specificity of ER-positive at the model's decision, LR+ and the specificity
    at 95% sensitivity, each with its 95% interval, on the two ER cohorts, one block per cohort,
    from ``stats/<cohort>_rows.csv``."""
    rows_by = {c: style.stats(c, 'rows') for c in COST_COHORTS}
    spec = [('Full bag (ABMIL)', 'ABMIL, every tile', 'all'),
            (f'ixtli, $k = {D}$', 'ixtli', str(D)), ('ixtli, $k = 4$', 'ixtli', '4'),
            (f'Random tiles, $k = {D}$', 'random tiles, ABMIL', str(D)),
            ('Random tiles, $k = 4$', 'random tiles, ABMIL', '4'),
            (f'Oracle attention top-$k$, $k = {D}$', 'attention oracle, ABMIL', str(D)),
            ('Oracle attention top-$k$, $k = 4$', 'attention oracle, ABMIL', '4'),
            (f'Attention sampling, $k = {D}$', 'attention sampling', str(D)),
            ('Attention sampling, $k = 4$', 'attention sampling', '4'),
            (f'ADMIL, $k = {D}$', 'ADMIL', str(D)), ('ADMIL, $k = 4$', 'ADMIL', '4'),
            (f'EAGLE, $k = {D}$', 'EAGLE', str(D)), ('EAGLE, $k = 4$', 'EAGLE', '4')]
    lines = []
    for c in COST_COHORTS:
        r = rows_by[c]
        lines.append('\\addlinespace')
        lines.append(f'\\multicolumn{{5}}{{l}}{{\\textit{{{style.COHORTS[c]}}}}} \\\\')
        for label, method, tiles in spec:
            row = r[(r.method == method) & (r.tiles.astype(str) == tiles)]
            if not len(row):
                continue
            row = row.iloc[0]
            lines.append(' & '.join([label, interval(row, 'sensitivity', ci=None), interval(row, 'specificity', ci=None),
                                     interval(row, 'lr_plus', 1, ci=None),
                                     interval(row, 'specificity_at_95_sensitivity', ci=None)]) + ' \\\\')
    header = [' & '.join(['Method', 'Sensitivity', 'Specificity', 'LR+', 'Specificity at 95\\% sens.']) + ' \\\\']
    tabular('operating', 'lcccc', header, lines)


def lesion_overlap_table():
    """Overlap of the scores with the annotated lesions of CAMELYON17, by lesion size: Dice of
    as many tiles as the lesion holds, the largest Dice over the thresholds, and the AUPRC, from
    ``camelyon17/<ixtli run>/lesion_overlap/summary.csv`` (``ixtli_experiments.evaluate.lesion_overlap``)."""
    s = pd.read_csv(os.path.join(style.ROOT, 'camelyon17', IXTLI, 'lesion_overlap', 'summary.csv'))
    stages = [('itc', 'ITC'), ('micro', 'Micro'), ('macro', 'Macro'), ('all', 'All')]
    measures = [('dice_at_lesion_size', 'Dice at lesion size'), ('max_dice', 'Largest Dice'), ('auprc', 'AUPRC')]
    sources = [("ixtli's selector (thumbnail)", 'selector'), ('Full-bag attention (every tile)', 'attention'),
               ('Hematoxylin (thumbnail)', 'hema')]
    def cell(source, stage, column):
        row = s[(s.source == source) & (s.stage == stage)]
        return float(row[column].iloc[0]) if len(row) else None
    rows = [(label, [cell(src, st, m) for m, _ in measures for st, _ in stages]) for label, src in sources]
    chance = [cell('selector', st, 'chance') for st, _ in stages]
    rows.append(('Chance', [c if m != 'max_dice' else None for m, _ in measures for c in chance]))
    header = group_header([(name, [lab for _, lab in stages]) for _, name in measures], first='Score', width=4)
    tabular('lesion_overlap', 'l' + 'cccc' * 3, header, render(rows, 12, best=range(12)))


def bcss_table():
    """Share of each tissue group among the chosen tiles that lie in the BCSS regions, the tumor
    tiles over those of random tiles, and the chosen tiles in the regions, summed over the slides,
    one block per budget of the curves; for random tiles the count is the expected one. The other
    classes, at most 0.01 of the tiles, are left out."""
    d = style.stats('tcga_brca_er', 'bcss')
    groups = ['tumor', 'stroma', 'inflammatory', 'necrosis']
    spec = [('Random tiles', 'random'), ('Oracle attention top-$k$', 'attention_topk'), ('ixtli', 'ixtli')]
    width = len(groups) + 3
    lines = []
    for k in style.BUDGETS:
        lines.append('\\addlinespace')
        lines.append(f'\\multicolumn{{{width}}}{{l}}{{\\textit{{$k = {k}$}}}} \\\\')
        for label, method in spec:
            g = d[d.method == f'{method}_k{k}'].set_index('group')
            if not len(g):
                continue
            cells = [interval(g.loc[n], 'share', ci=('share_ci_low', 'share_ci_high')) for n in groups]
            tumor = g.loc['tumor']
            ratio = '1.0' if method == 'random' else interval(
                tumor, 'enrichment', 1, ci=('enrichment_ci_low', 'enrichment_ci_high'))
            tiles = f'{tumor.labelled_chosen_per_slide * tumor.slides:,.0f}'
            lines.append(' & '.join([label] + cells + [ratio, tiles]) + ' \\\\')
    header = [' & '.join(['Method', f'\\multicolumn{{{len(groups)}}}{{c}}{{Share of the chosen tiles in the regions}}',
                          'Tumor tiles', 'Tiles']) + ' \\\\',
              f'\\cmidrule(lr){{2-{len(groups) + 1}}}',
              ' & '.join(['', 'Tumor', 'Stroma', 'Inflammatory', 'Necrosis', 'over random', 'in regions']) + ' \\\\']
    tabular('bcss', 'l' + 'c' * (width - 1), header, lines)


def perfold_table():
    spec = [(f'ixtli, $k = {D}$', IXTLI, 'selector_sample', D),
            ('ixtli, $k = 4$', IXTLI, 'selector_sample', 4),
            ('Full bag (ABMIL)', FULL, 'random', 0),
            (f'Random tiles, $k = {D}$', FULL, 'random', D),
            (f'Oracle attention top-$k$, $k = {D}$', FULL, 'attention_topk', D)]
    rows = []
    for c in COHORTS:
        rows.append('!' + style.COHORTS[c])
        for label, run, strategy, k in spec:
            f = folds(c, run, strategy, k)
            rows.append((label, [None] * 10 if f is None else [float(x) for x in f]))
    header = [' & '.join(['Method'] + [f'Fold {k}' for k in range(10)]) + ' \\\\']
    tabular('perfold', 'l' + 'c' * 10, header, render(rows, 10, best=range(10)))


if __name__ == '__main__':
    main_table()
    ablation_table()
    ablation_star_table()
    ablation_main_table()
    ablation_components_table()
    efficiency_table()
    time_stages_table()
    segmentation_table()
    encoders_table()
    symmetric_table()
    tests_table()
    calibration_table()
    intervals_table()
    perclass_table()
    subgroups_table()
    operating_table()
    lesion_overlap_table()
    bcss_table()
    a7_table()
    balacc_mcc_table()
    smallest_k_table()
    gpu_hours_table()
    perfold_table()
