"""Qualitative examples of ixtli at the deployment budget (``style.DEPLOY`` tiles): thumbnail, score map, drawn tiles and the tiles.

One row per slide, four slides from the test partition of fold 0, classified by the fold-0
models of ``ixtli_temp05_seed32``: an ER-negative and an ER-positive slide of
TCGA-BRCA ER, each the test slide of its class whose probability of
the true class at 64 tiles is the highest, with the full-bag ABMIL also correct; one failure
case of TCGA-BRCA ER, the slide that ixtli at 64 tiles misclassifies while the full bag
classifies it correctly, the one with the largest gap between the two probabilities; and one
failure case of CAMELYON17, the positive slide with a micrometastasis or isolated tumor
cells that ixtli at 64 tiles classifies as negative while the full bag classifies it
correctly, again the one with the largest gap. Columns (a) to (c) show
one window of the 1024 px thumbnail (square as the selector reads it) on the tissue fragment
that holds the most of the 64 drawn tiles (``fragment``): (a) the thumbnail; (b) the score map
of the U-Net, drawn as CLAM draws its heatmaps (``style.heatmap``: the slide's values between
their 1st and 99th percentile, turbo at half opacity); (c) the drawn tiles in the fragment as
small squares, the six shown in (d) filled; (d) the six drawn tiles of highest score in the
fragment, read from the slide at level 0 and resized to 256 px (20x). The black background of
the CAMELYON17 thumbnails is shown white; the U-Net reads the thumbnail as it is. Each row is labeled with the cohort, the
true label and the probability of the true class, P(ER−), P(ER+) or P(metastasis), of ixtli at
64 tiles and of the full bag.

Probabilities are the mean over the 30 draws of
``<cohort>/ixtli_temp05_seed32/evaluation/predictions/fold_0_selector_sample.npz`` at the
budget 64 and, for the full bag, ``<cohort>/abmil_nodropout/evaluation/predictions/
fold_0_random.npz`` at the budget 0; the lesion group of CAMELYON17 is the ``stage`` column
of ``cohorts/camelyon17/labels.csv``. The score map is the fold-0 U-Net
(``checkpoints/unet_fold_0.pt``) run on the cached 1024 px thumbnail; the draw is the
inference rule of ixtli (``ixtli_experiments.evaluate.strategies.choose``, ``selector_sample``) with a
fixed seed. The slide ids and probabilities of the three rows are printed.
"""
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

import style
from ixtli import config
from ixtli.data.slides import ThumbnailCache, read_coords, thumbnail_tensor, tile_cells
from ixtli_experiments.evaluate.strategies import choose
from ixtli.models.unet import build_unet
from ixtli.utils.openslide import openslide

RUN, FULL_RUN = 'ixtli_temp05_seed32', 'abmil_nodropout'
FOLD, K, T = 0, style.DEPLOY, 0.5
THUMBNAIL, GRID = 1024, 336                         # selector input and score-map side
TILE_PX, N_TILES, GAP_PX = 256, 6, 10               # strip of column (d)
SEED = 32
COHORT_FILES = {c: style.cohort_file(c) for c in ('tcga_brca_er', 'camelyon17')}
CLASS_NAMES = {'ER-': 'ER−', 'ER+': 'ER+'}
LESIONS = {'itc': 'Isolated tumor cells', 'micro': 'Micrometastasis', 'macro': 'Macrometastasis'}
RED = style.METHODS['ixtli']['color']
FRAME = '#bbbbbb'                                   # thin frame around the thumbnails


def probabilities(cohort_name):
    """Probability of the true class of every test slide of fold 0, ixtli at K and full bag."""
    base = os.path.join(style.ROOT, cohort_name)
    a = np.load(os.path.join(base, RUN, 'evaluation', 'predictions',
                             f'fold_{FOLD}_selector_sample.npz'))
    b = np.load(os.path.join(base, FULL_RUN, 'evaluation', 'predictions', f'fold_{FOLD}_random.npz'))
    rows = np.arange(len(a['labels']))
    p_ixtli = a['probs'][int(np.flatnonzero(a['budgets'] == K)[0])].mean(1)[rows, a['labels']]
    full = pd.Series(b['probs'][int(np.flatnonzero(b['budgets'] == 0)[0])].mean(1)[
        np.arange(len(b['labels'])), b['labels']], index=b['slide_ids'])
    return pd.DataFrame({'slide_id': a['slide_ids'], 'label': a['labels'], 'p_ixtli': p_ixtli,
                         'p_full': full.loc[a['slide_ids']].values})


def pick_correct(table, label):
    """The slide of a class with the highest ixtli probability, the full bag also correct."""
    rows = table[(table.label == label) & (table.p_full > 0.5)]
    return rows.loc[rows.p_ixtli.idxmax()]


def pick_miss(table):
    """The slide that ixtli misclassifies and the full bag classifies, by the largest gap."""
    rows = table[(table.p_ixtli < 0.5) & (table.p_full > 0.5)]
    return rows.loc[(rows.p_full - rows.p_ixtli).idxmax()], len(rows)


def pick_failure(table):
    """The small-lesion positive that ixtli misses and the full bag finds, by the largest gap."""
    stage = pd.read_csv(os.path.join(style.HERE, '..', '..', 'cohorts', 'camelyon17',
                                     'labels.csv')).set_index('slide_id').stage
    rows = table.assign(stage=stage.loc[table.slide_id].values)
    rows = rows[(rows.label == 1) & rows.stage.isin(['itc', 'micro'])
                & (rows.p_ixtli < 0.5) & (rows.p_full > 0.5)]
    return rows.loc[(rows.p_full - rows.p_ixtli).idxmax()], len(rows)


def selector(cohort_name):
    """The fold-0 U-Net of the run, on the CPU."""
    unet = build_unet('resnet34', out_size=GRID, pretrained=False)
    path = os.path.join(style.ROOT, cohort_name, RUN, 'checkpoints', f'unet_fold_{FOLD}.pt')
    unet.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return unet.eval()


def score_slide(cohort, unet, slide_id, rng, k=None):
    """Thumbnail, tile geometry, per-tile scores and one draw of ``k`` tiles of a slide (K by default)."""
    thumb, level0 = ThumbnailCache(cohort, config.cache_dir(style.ROOT, cohort), THUMBNAIL).get(slide_id)
    coords, _ = read_coords(cohort, slide_id)
    with h5py.File(cohort.coords_path(slide_id), 'r') as f:
        size0 = int(f['coords'].attrs['patch_size_level0'])
    with torch.no_grad():
        smap = unet(thumbnail_tensor(thumb, 'cpu'))[0, 0].numpy()
    gx, gy = tile_cells(coords, level0, GRID)
    scores = smap[gy, gx].astype(np.float64)
    drawn = choose('selector_sample', k or K, len(coords), rng, scores, coords, T)
    drawn = drawn[np.argsort(scores[drawn])[::-1]]                 # highest score first
    return dict(thumb=thumb, level0=level0, coords=coords, size0=size0, smap=smap,
                gx=gx, gy=gy, scores=scores, drawn=drawn)


def read_tiles(cohort, slide_id, coords, size0):
    """Level-0 tiles of a slide at the given corners, resized to TILE_PX."""
    slide = openslide.OpenSlide(cohort.slide_path('wsi', slide_id))
    try:
        return [np.asarray(slide.read_region((int(x), int(y)), 0, (size0, size0)).convert('RGB')
                           .resize((TILE_PX, TILE_PX), Image.Resampling.LANCZOS))
                for x, y in coords]
    finally:
        slide.close()


def strip(tiles):
    """The tiles side by side on a white band."""
    out = np.full((TILE_PX, N_TILES * TILE_PX + (N_TILES - 1) * GAP_PX, 3), 255, dtype=np.uint8)
    for i, tile in enumerate(tiles):
        x = i * (TILE_PX + GAP_PX)
        out[:, x:x + TILE_PX] = tile
    return out


def lightened(thumb, amount=0.5):
    """The thumbnail blended towards white, as a background for overlays."""
    return (255 - (255 - thumb.astype(np.float32)) * (1 - amount)).astype(np.uint8)


def whitened(thumb, level=40):
    """The thumbnail with its near-black background, the dark regions that touch its border,
    set to white."""
    from scipy.ndimage import label
    regions, _ = label(thumb.max(axis=2) < level)
    edge = np.unique(np.concatenate([regions[0], regions[-1], regions[:, 0], regions[:, -1]]))
    out = thumb.copy()
    out[np.isin(regions, edge[edge > 0])] = 255
    return out


def fragment(s, margin=0.12, smallest=0.3, largest=0.5):
    """Square window (x0, x1, y0, y1) in thumbnail pixels on the tissue fragment that holds the
    most drawn tiles: around the whole fragment with a margin, between ``smallest`` and
    ``largest`` of the thumbnail on a side; a fragment larger than that is cut to the window
    centred on the median of its drawn tiles."""
    from scipy.ndimage import label
    span = style.tile_span(s['size0'], s['level0'], GRID)
    regions, _ = label(style.tissue_mask(s['gx'], s['gy'], GRID, span))
    gx, gy = s['gx'][s['drawn']], s['gy'][s['drawn']]
    held = np.bincount(regions[gy, gx], minlength=regions.max() + 1)
    held[0] = 0
    ys, xs = np.nonzero(regions == held.argmax())
    cell = THUMBNAIL / GRID
    x0, x1, y0, y1 = xs.min() * cell, (xs.max() + 1) * cell, ys.min() * cell, (ys.max() + 1) * cell
    side = max(x1 - x0, y1 - y0, smallest * THUMBNAIL) * (1 + 2 * margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if side > largest * THUMBNAIL:
        side = largest * THUMBNAIL
        mine = regions[gy, gx] == held.argmax()
        cx, cy = (np.median(gx[mine]) + 0.5) * cell, (np.median(gy[mine]) + 0.5) * cell
    cx = min(max(cx, side / 2), THUMBNAIL - side / 2)
    cy = min(max(cy, side / 2), THUMBNAIL - side / 2)
    return cx - side / 2, cx + side / 2, cy - side / 2, cy + side / 2


def tile_centres(s):
    """Centres of the tiles in thumbnail pixels."""
    w, h = s['level0']
    c = s['coords'] + s['size0'] / 2
    return c[:, 0] / w * THUMBNAIL, c[:, 1] / h * THUMBNAIL


def main():
    style.setup()
    cohorts = {name: config.load_cohort(path) for name, path in COHORT_FILES.items()}
    tables = {name: probabilities(name) for name in cohorts}

    cases = []
    for name, labels in (('tcga_brca_er', (0, 1)),):
        for label in labels:
            row = pick_correct(tables[name], label)
            cases.append((name, row, CLASS_NAMES[cohorts[name].classes[label]]))
    row, n_misses = pick_miss(tables['tcga_brca_er'])
    cases.append(('tcga_brca_er', row, CLASS_NAMES[cohorts['tcga_brca_er'].classes[int(row.label)]]))
    row, n_candidates = pick_failure(tables['camelyon17'])
    cases.append(('camelyon17', row, LESIONS[row.stage]))

    unets = {name: selector(name) for name in cohorts}
    extent = (0, THUMBNAIL, THUMBNAIL, 0)
    strip_ratio = (N_TILES * TILE_PX + (N_TILES - 1) * GAP_PX) / TILE_PX
    widths = [1, 1, 1, strip_ratio]
    left, right, wspace, hspace = 0.155, 0.995, 0.05, 0.1
    cell = style.DOUBLE * (right - left) / (sum(widths) + 3 * wspace * sum(widths) / 4)
    rows_height = len(cases) * cell * (1 + hspace) + 0.55
    fig, axes = plt.subplots(len(cases), 4, figsize=(style.DOUBLE, rows_height),
                             gridspec_kw=dict(width_ratios=widths, wspace=wspace, hspace=hspace))
    fig.subplots_adjust(left=left, right=right, top=1 - 0.32 / rows_height,
                        bottom=0.28 / rows_height)

    print(f'{"cohort":13s} {"slide":60s} {"label":22s} {"tiles":>6s} {"ixtli":>6s} {"full":>6s} '
          f'{"top64":>6s}')
    for r, (name, row, class_name) in enumerate(cases):
        rng = np.random.default_rng([SEED, FOLD, r])
        s = score_slide(cohorts[name], unets[name], row.slide_id, rng)
        p = np.exp((s['scores'] - s['scores'].max()) / T)
        top64 = np.sort(p)[::-1][:K].sum() / p.sum()               # draw mass of the top K
        x0, x1, y0, y1 = fragment(s)
        cx, cy = tile_centres(s)
        inside = s['drawn'][(cx[s['drawn']] >= x0) & (cx[s['drawn']] < x1)
                            & (cy[s['drawn']] >= y0) & (cy[s['drawn']] < y1)]
        shown = inside[:N_TILES]                                    # drawn is by score, highest first
        tiles = read_tiles(cohorts[name], row.slide_id, s['coords'][shown], s['size0'])
        print(f'{name:13s} {row.slide_id:60s} {class_name:22s} {len(s["coords"]):6d} '
              f'{row.p_ixtli:6.3f} {row.p_full:6.3f} {top64:6.3f}  fragment {x1 - x0:.0f} px, '
              f'{len(inside)} drawn tiles in it')
        thumb = whitened(s['thumb']) if name == 'camelyon17' else s['thumb']
        zoom = THUMBNAIL / (x1 - x0)

        ax_a, ax_b, ax_c, ax_d = axes[r]
        ax_a.imshow(thumb, extent=extent, interpolation='antialiased')
        ax_b.imshow(thumb, extent=extent, interpolation='antialiased')
        ax_b.imshow(style.heatmap(s['scores'], s['gx'], s['gy'], GRID, dense=s['smap'].astype(np.float64),
                                  span=style.tile_span(s['size0'], s['level0'], GRID)),
                    extent=extent, interpolation='bilinear')
        ax_c.imshow(lightened(thumb), extent=extent, interpolation='antialiased')
        ax_c.scatter(cx[inside], cy[inside], s=4 * zoom, marker='s', facecolors='none',
                     edgecolors=RED, linewidths=0.5, zorder=3)
        ax_c.scatter(cx[shown], cy[shown], s=6 * zoom, marker='s', facecolors=RED, edgecolors='white',
                     linewidths=0.3, zorder=4)
        for ax in (ax_a, ax_b, ax_c):
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
        ax_d.imshow(strip(tiles), interpolation='antialiased')
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(ax is not ax_d)
                spine.set_linewidth(0.4)
                spine.set_color(FRAME)
        # The probability of the true class, named by that class.
        target = 'P(metastasis)' if name == 'camelyon17' else f'P({class_name})'
        ax_a.set_ylabel(f'{style.COHORTS[name]}, {class_name}\n{target} at {K} tiles {row.p_ixtli:.2f}\n'
                        f'full bag {row.p_full:.2f}', rotation=0, ha='right', va='center',
                        fontsize=7.5, labelpad=6)

    titles = ['(a) Thumbnail,\none fragment', '(b) U-Net\nscores', '(c) Drawn tiles\nin it',
              f'(d) {N_TILES} drawn tiles of highest score in the fragment, read at 20× ({TILE_PX} px)']
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=8, pad=3)

    first, last = axes[-1][0].get_position(), axes[-1][2].get_position()
    cax = fig.add_axes([first.x0, first.y0 - 0.2 / rows_height, last.x1 - first.x0, 0.06 / rows_height])
    style.score_colorbar(fig, cax)

    print(f'TCGA-BRCA ER: {n_misses} slides of fold {FOLD} misclassified by ixtli at {K} tiles and '
          f'classified by the full bag; the row shows the largest gap')
    print(f'CAMELYON17: {n_candidates} small-lesion positives of fold {FOLD} missed by ixtli at '
          f'{K} tiles and found by the full bag; the row shows the largest gap')
    style.save(fig, 'qualitative')


if __name__ == '__main__':
    main()
