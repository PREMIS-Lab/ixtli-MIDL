"""Names, colours and data helpers shared by the figures and tables of the paper.

Every figure reads the evaluations under the output root (``IXTLI_OUTPUT``), the statistics
under ``<root>/stats`` and the cost files under ``<root>/cost``, and is written as a PDF
into ``article/figures/``. A single column is 3.25 in wide, both columns 6.875 in.

Only the public cohorts are drawn; the figures of the paper also hold two private cohorts,
which are not distributed.
"""
import glob
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = os.environ.get('IXTLI_OUTPUT', 'outputs')
HERE = os.path.dirname(os.path.abspath(__file__))

SINGLE, DOUBLE = 3.25, 6.875                       # figure widths in inches
BUDGETS = [4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]

COHORTS = {'tcga_brca_er': 'TCGA-BRCA ER', 'ubc_ocean': 'UBC-OCEAN',
           'tcga_rcc': 'TCGA-RCC', 'camelyon17': 'CAMELYON17'}
MAIN_COHORTS = ['tcga_brca_er', 'ubc_ocean', 'tcga_rcc']
# The order of the cohorts in every table and figure.
ORDER = ['tcga_brca_er', 'ubc_ocean', 'tcga_rcc', 'camelyon17']

# The methods as the paper names them: label, colour, marker and line style.
# Colours from seaborn's "deep" palette, with the references in neutral tones.
DEEP = sns.color_palette('deep').as_hex()           # blue orange green red purple brown pink grey olive cyan
METHODS = {
    'ixtli':      dict(label='Ixtli',                 color=DEEP[3], marker='o', ls='-'),
    'full':       dict(label='Full bag (ABMIL)',       color='#2d3436', marker='s', ls='--'),
    'random':     dict(label='Random tiles',           color=DEEP[7], marker='v', ls='-'),
    'grid':       dict(label='Grid',                   color='#bdbdbd', marker='^', ls='-'),
    'hema':       dict(label='Hematoxylin',           color=DEEP[5], marker='D', ls='-'),
    'oracle':     dict(label='Oracle attention top-k',color=DEEP[0], marker='P', ls='-.'),
    'zoommil':    dict(label='ZoomMIL',                color=DEEP[2], marker='X', ls='none'),
    'hdmil':      dict(label='HDMIL',                  color=DEEP[4], marker='*', ls='none'),
    'lrmil':      dict(label='LRMIL',                  color=DEEP[1], marker='h', ls='none'),
    'admil':      dict(label='ADMIL',                  color=DEEP[6], marker='s', ls='-'),
    'ats':        dict(label='Attention sampling',     color=DEEP[8], marker='p', ls='-'),
    'eagle':      dict(label='EAGLE',                  color='#1f7a7a', marker='d', ls='-'),
    'thumbnail':  dict(label='Thumbnail CNN',          color=DEEP[9], marker='x', ls=':'),
}
IXTLI_LIGHT = sns.light_palette(DEEP[3], 4).as_hex()[2]   # a second ixtli curve, lighter
PASTEL = sns.color_palette('pastel').as_hex()         # fills: the stages of the cost bars
# Full-bag heads, in the order of the tables.
HEADS = {'abmil_nodropout': 'ABMIL', 'clam': 'CLAM-SB', 'clam_mb': 'CLAM-MB', 'dsmil': 'DSMIL',
         'acmil': 'ACMIL', 'transmil': 'TransMIL', 'dtfd_mil': 'DTFD-MIL'}
# The run and strategy behind each curve of the main figure.
CURVES = {
    'ixtli':  ('ixtli_temp05_seed32', 'selector_sample'),
    'random': ('abmil_nodropout', 'random'),
    'grid':   ('abmil_nodropout', 'grid'),
    'hema':   ('abmil_nodropout', 'hema_sample'),
    'oracle': ('abmil_nodropout', 'attention_topk'),
    'admil':  ('admil', 'admil'),
    'eagle':  ('eagle', 'eagle'),
}
REFERENCE_T1 = 'ixtli_seed32'                      # the ablations ran with T = 1 against this run

# The deployment budget of the paper: the tiles Ixtli reads at inference in the main comparison,
# with the statistics and the cost of every method computed at it. ZoomMIL reaches it with its
# model trained for k = 16 zooming into k = 64 tiles per level at test (4k tiles at 20x).
DEPLOY = 256
STATS = 'stats_k256'                               # <root>/<STATS>: result_statistics.py --deploy 256
FLOPS = '{cohort}_flops_deploy256'                 # <root>/cost: every method, the 256-tile rows included
TIME_SUMMARY = 'time_summary_deploy256'
TIMED_AT_DEPLOY = True                             # the times of the text are those of the deployment budget
ZOOMMIL_DEPLOY = dict(run='zoommil_k16', evaluation='evaluation_256', k=DEPLOY,
                      flops='ZoomMIL, k = 64', time='ZoomMIL k = 64')


# A TrueType file for the text of the figures (the paper uses Quadraat Sans, a commercial face);
# without it the figures fall back to Nimbus Sans, Helvetica, Arial or DejaVu Sans.
FONT_FILE = os.path.expanduser(os.environ.get('IXTLI_FONT', ''))


def figure_font():
    """The family name of ``FONT_FILE``, registered with matplotlib, or Nimbus Sans without it."""
    from matplotlib import font_manager
    if FONT_FILE and os.path.isfile(FONT_FILE):
        font_manager.fontManager.addfont(FONT_FILE)
        return font_manager.FontProperties(fname=FONT_FILE).get_name()
    return 'Nimbus Sans'


def setup(font=None):
    """Seaborn's paper theme with the "deep" palette, then the sizes of the paper: 9 pt text in
    ``font`` (``IXTLI_FONT``, else Nimbus Sans or the next available sans-serif face),
    thin axes, PDF output with embedded fonts."""
    font = font or figure_font()
    sns.set_theme(context='paper', style='ticks', palette='deep')
    matplotlib.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': [font, 'Nimbus Sans', 'Helvetica', 'Arial', 'DejaVu Sans'],
        # 'sans' is the font.sans-serif list, so the family name need not parse as a font property
        'mathtext.fontset': 'custom', 'mathtext.rm': 'sans', 'mathtext.it': 'sans:italic',
        'mathtext.bf': 'sans:bold', 'mathtext.cal': 'sans', 'mathtext.sf': 'sans', 'axes.edgecolor': '#444444', 'xtick.color': '#444444',
        'ytick.color': '#444444', 'axes.labelcolor': '#222222', 'text.color': '#222222',
        'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'axes.linewidth': 0.6,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'lines.linewidth': 1.4,
        'lines.markersize': 3.5, 'legend.frameon': False, 'axes.spines.top': False,
        'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'figure.dpi': 150, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
        # Raster parts (thumbnails, tiles, score maps, the drawn teaser) are resampled at this
        # density in the PDF; the default, the figure's 150, blurs them once printed.
        'savefig.dpi': 600,
    })


def legend_under(fig, axes, handles, labels=None, gap=0.0, **kwargs):
    """A figure legend centred under ``axes``, its top ``gap`` inches below their lowest tick
    label or axis label; the saved figure, cropped to its artists, grows to hold it."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    low = min(ax.get_tightbbox(renderer).y0 for ax in np.atleast_1d(axes))
    y = (low - gap * fig.dpi) / fig.bbox.height
    if labels is not None:
        kwargs['labels'] = labels
    return fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, y), **kwargs)


def save(fig, name):
    """Write ``name.pdf`` next to this file and close the figure."""
    path = os.path.join(HERE, name if name.endswith('.pdf') else name + '.pdf')
    fig.savefig(path)
    plt.close(fig)
    print(f'-> {path}')
    return path


def metrics(cohort, run, evaluation='evaluation'):
    """Per-fold metrics of one evaluation, all folds concatenated with a ``fold`` column.

    Returns an empty frame when any of the ten folds is missing, so that unfinished runs are
    left out of the figures.
    """
    files = [os.path.join(ROOT, cohort, run, evaluation, f'fold_{k}_metrics.csv') for k in range(10)]
    if not all(os.path.exists(f) for f in files):
        return pd.DataFrame()
    return pd.concat([pd.read_csv(f).assign(fold=k) for k, f in enumerate(files)], ignore_index=True)


def curve(df, strategy):
    """Mean and standard deviation over the folds of the AUROC of a strategy at each budget.

    Returns a frame with ``k`` (0 for every tile), ``mean`` and ``std``, ordered by budget.
    """
    x = df[df.strategy == strategy].groupby('k').auroc
    out = pd.DataFrame({'mean': x.mean(), 'std': x.std(ddof=1)}).reset_index()
    return out.sort_values('k').reset_index(drop=True)


def full_bag(cohort, run='abmil_nodropout'):
    """AUROC with every tile of a full-bag model: mean and std over the folds."""
    c = curve(metrics(cohort, run), 'random')
    row = c[c.k == 0]
    return float(row['mean'].iloc[0]), float(row['std'].iloc[0])


def budget_axis(ax, every_tile=True, labeled=None, names=None):
    """Log-scaled budget axis and, optionally, 'all' at the right.

    The ``labeled`` budgets (every budget by default) and 'all' are major ticks with their value,
    written as ``names`` gives it where it does; the other budgets are short unlabeled ticks.
    """
    from matplotlib.ticker import NullFormatter
    labeled = set(BUDGETS) if labeled is None else set(labeled)
    names = names or {}
    major = [b for b in BUDGETS if b in labeled]
    labels = [names.get(b, str(b)) for b in major]
    ax.set_xscale('log', base=2)
    if every_tile:
        major.append(BUDGETS[-1] * 4)
        labels.append('all')
    ax.set_xticks(major)
    ax.set_xticklabels(labels)
    ax.set_xticks([b for b in BUDGETS if b not in labeled], minor=True)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis='x', which='minor', length=1.5, width=0.5)
    ax.set_xlabel('Tiles classified per slide')


def marked(ks, labeled):
    """Which points of a curve over the budgets ``ks`` carry a marker: the labeled budgets and
    every tile (0)."""
    return [int(k) == 0 or int(k) in labeled for k in ks]


def x_of(k, every_tile_at=BUDGETS[-1] * 4):
    """Position of a budget on :func:`budget_axis`; 0 (every tile) goes to the right end."""
    return every_tile_at if k == 0 else k


def stats(cohort, kind):
    """The ``rows`` or ``tests`` table of ``scripts/result_statistics.py`` for a cohort."""
    return pd.read_csv(os.path.join(ROOT, STATS, f'{cohort}_{kind}.csv'))


def cost(name):
    """A table under ``<root>/cost``: counts, flops, time_<cohort>, time_summary, training_gpu_hours."""
    return pd.read_csv(os.path.join(ROOT, 'cost', name if name.endswith('.csv') else name + '.csv'))


def cohort_file(cohort):
    """The cohort file of a cohort: ``cohorts/local/<cohort>.yaml`` when it exists (a site-specific
    copy, ignored by git), else ``cohorts/<cohort>/cohort.yaml``."""
    base = os.path.join(HERE, '..', '..', 'cohorts')
    local = os.path.join(base, 'local', f'{cohort}.yaml')
    return local if os.path.exists(local) else os.path.join(base, cohort, 'cohort.yaml')


def results_table():
    """The table of every experiment, as published with the site (one row per run and selection)."""
    path = os.path.join(HERE, '..', '..', 'site', 'build', 'results_table.csv')
    return pd.read_csv(path, keep_default_na=False)


# Heatmaps over a slide, drawn as CLAM draws its attention, in turbo (an even rainbow) at half
# opacity on the tissue.
HEATMAP = dict(cmap='turbo', alpha=0.55, sigma=1.5)


def tile_span(size0, level0_size, grid):
    """Width and height of a tile in cells of a ``grid`` x ``grid`` map of the slide."""
    w, h = level0_size
    return size0 / w * grid, size0 / h * grid


def footprint(gx, gy, grid, span=(1.0, 1.0)):
    """The cells each tile covers: from its corner cell, ``span`` cells (its width and height) to
    the right and down. Returns the rows, the columns and the tile of every covered cell."""
    w, h = (max(1, int(np.ceil(v - 1e-9))) for v in span)
    dy, dx = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    rows = np.clip(gy[:, None] + dy.ravel()[None], 0, grid - 1).ravel()
    cols = np.clip(gx[:, None] + dx.ravel()[None], 0, grid - 1).ravel()
    return rows, cols, np.repeat(np.arange(len(gx)), w * h)


def tissue_mask(gx, gy, grid, span=(1.0, 1.0)):
    """The cells of a ``grid`` x ``grid`` map that hold tissue: the footprints of the tiles,
    closed and filled."""
    from scipy.ndimage import binary_closing, binary_fill_holes
    rows, cols, _ = footprint(gx, gy, grid, span)
    m = np.zeros((grid, grid), dtype=bool)
    m[rows, cols] = True
    return binary_fill_holes(binary_closing(m, iterations=2))


def heatmap(values, gx, gy, grid, dense=None, span=(1.0, 1.0)):
    """An RGBA heatmap of per-tile ``values`` over the tissue of a slide.

    The values of the slide are normalized between their 1st and 99th percentile and mapped
    through ``HEATMAP['cmap']``, at ``HEATMAP['alpha']`` on the tissue and transparent elsewhere.
    A ``dense`` map on the grid (the U-Net's) is drawn as it is; otherwise each tile's value
    covers its footprint (``span``, the tile's width and height in cells) and is spread with a
    Gaussian of ``HEATMAP['sigma']`` cells, the counterpart of the overlapping patches of CLAM's
    heatmaps.
    """
    from scipy.ndimage import gaussian_filter
    lo, hi = np.percentile(values, 1), np.percentile(values, 99)
    if dense is None:
        total, count = np.zeros((grid, grid)), np.zeros((grid, grid))
        rows, cols, tile = footprint(gx, gy, grid, span)
        np.add.at(total, (rows, cols), np.asarray(values)[tile])
        np.add.at(count, (rows, cols), 1.0)
        smooth = gaussian_filter(count, HEATMAP['sigma'])
        dense = np.where(smooth > 1e-6, gaussian_filter(total, HEATMAP['sigma']) / np.maximum(smooth, 1e-6), lo)
    norm = np.clip((dense - lo) / max(hi - lo, 1e-12), 0, 1)
    rgba = plt.get_cmap(HEATMAP['cmap'])(norm)
    rgba[..., 3] = HEATMAP['alpha'] * tissue_mask(gx, gy, grid, span)
    return rgba


def score_colorbar(fig, cax):
    """Horizontal bar of the heatmap colormap in ``cax``, with lower score written to its left and
    higher score to its right."""
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    cbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=HEATMAP['cmap']), cax=cax,
                        orientation='horizontal', ticks=[])
    for x, text, ha, dx in ((0, 'Lower score', 'right', -3), (1, 'Higher score', 'left', 3)):
        cax.annotate(text, xy=(x, 0.5), xycoords='axes fraction', xytext=(dx, 0),
                     textcoords='offset points', ha=ha, va='center', fontsize=7)
    cbar.outline.set_visible(False)
    return cbar


def blend(image, rgba):
    """An RGB image (uint8) with an RGBA overlay composited on it, at the overlay's size."""
    from PIL import Image
    h, w = rgba.shape[:2]
    base = np.asarray(Image.fromarray(image).resize((w, h), Image.LANCZOS), dtype=float) / 255.0
    a = rgba[..., 3:4]
    return (255 * (base * (1 - a) + rgba[..., :3] * a)).astype(np.uint8)
