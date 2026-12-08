"""The MIL heads inside ixtli on two slides: the selector's scores, the head's attention and
the prediction.

One row per head trained inside ixtli on TCGA-BRCA ER with T = 1, the runs of the head
ablation: gated attention (ABMIL, the reference), CLAM-SB (instance loss), CLAM-MB, DSMIL
and ACMIL. Two test slides of fold 0, an ER-negative and an ER-positive one, each the slide of
its class that the reference run classifies with the highest probability at 64 tiles with the
full bag also correct. For each head and slide: the scores of that run's U-Net on the
thumbnail, with the 64 tiles of one draw as squares, and the attention of the head over every
tile of the slide, where the attention is the per-tile logit that the whole-bag branch gives
(``head.attend``; the log of the mean attention for the heads with several branches). Both
are drawn with ``style.heatmap``, as CLAM draws its heatmaps: the values of a slide normalized
between their 1st and 99th percentile, turbo at half opacity over the thumbnail, the per-tile
attention spread with a Gaussian of 1.5 grid cells. The probability of the true class at 64 tiles is the mean over the 30 draws of
``<run>/evaluation/predictions/fold_0_selector_sample.npz``. The top row shows the thumbnails.
"""
import os

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import style
from ixtli import config
from ixtli.data.slides import FeatureStore, ThumbnailCache, read_coords, thumbnail_tensor, tile_cells
from ixtli_experiments.evaluate.degradation import read_run
from ixtli_experiments.evaluate.strategies import choose
from ixtli.models.heads import build_ixtli_head
from ixtli.models.mil import load_state
from ixtli.models.unet import build_unet
from make_qualitative import COHORT_FILES, FOLD, GRID, K, THUMBNAIL, pick_correct

COHORT = 'tcga_brca_er'
HEADS = [('ixtli_seed32', 'Ixtli-ABMIL\n(reference)'), ('ixtli_clust_seed32', 'Ixtli-CLAM-SB'),
         ('ixtli_clammb_seed32', 'Ixtli-CLAM-MB'), ('ixtli_dsmil_seed32', 'Ixtli-DSMIL'),
         ('ixtli_acmil_seed32', 'Ixtli-ACMIL')]
SEED = 32
RED = style.METHODS['ixtli']['color']
FRAME = '#bbbbbb'
def probabilities(run):
    """Probability of the true class at K tiles of every test slide of fold 0 of a run."""
    a = np.load(os.path.join(style.ROOT, COHORT, run, 'evaluation', 'predictions',
                             f'fold_{FOLD}_selector_sample.npz'))
    rows = np.arange(len(a['labels']))
    p = a['probs'][int(np.flatnonzero(a['budgets'] == K)[0])].mean(1)[rows, a['labels']]
    return dict(zip(a['slide_ids'], p))


def models(run):
    """The fold-0 U-Net and head of a run, on the CPU, with the run's sampling temperature."""
    path = os.path.join(style.ROOT, COHORT, run)
    settings = read_run(path)
    unet = build_unet(settings['unet_arch'], out_size=GRID, pretrained=False)
    unet.load_state_dict(torch.load(os.path.join(path, 'checkpoints', f'unet_fold_{FOLD}.pt'),
                                    map_location='cpu', weights_only=True))
    cohort = config.load_cohort(COHORT_FILES[COHORT])
    head = build_ixtli_head(cohort.feature_dim, cohort.n_classes, settings)
    head = load_state(head, os.path.join(path, 'checkpoints', f'head_fold_{FOLD}.pt'))
    return unet.eval(), head.eval(), float(settings.get('sample_temperature', 1.0))


def slide_maps(cohort, slide_id, unet, head, temperature, rng):
    """Thumbnail, draw-probability map with one draw of K tiles, and attention map of a slide."""
    thumb, level0 = ThumbnailCache(cohort, config.cache_dir(style.ROOT, cohort), THUMBNAIL).get(slide_id)
    coords, _ = read_coords(cohort, slide_id)
    gx, gy = tile_cells(coords, level0, GRID)
    with torch.no_grad():
        smap = unet(thumbnail_tensor(thumb, 'cpu'))[0, 0].numpy()
        x = FeatureStore(cohort).tensor(cohort.feature_path(slide_id), 'cpu')
        a, _ = head.attend(x)
    scores = smap[gy, gx].astype(np.float64)
    drawn = choose('selector_sample', K, len(coords), rng, scores, coords, temperature)
    with h5py.File(cohort.coords_path(slide_id), 'r') as f:
        size0 = int(f['coords'].attrs['patch_size_level0'])
    w, h = level0
    cx = (coords[:, 0] + size0 / 2) / w * THUMBNAIL
    cy = (coords[:, 1] + size0 / 2) / h * THUMBNAIL
    span = style.tile_span(size0, level0, GRID)
    return dict(thumb=thumb,
                scores=style.heatmap(scores, gx, gy, GRID, dense=smap.astype(np.float64), span=span),
                attention=style.heatmap(a.numpy().astype(np.float64), gx, gy, GRID, span=span),
                cx=cx[drawn], cy=cy[drawn], n=len(coords))


def main():
    style.setup()
    cohort = config.load_cohort(COHORT_FILES[COHORT])
    ref = probabilities(HEADS[0][0])
    table = pd.DataFrame({'slide_id': list(ref), 'p_ixtli': list(ref.values())})
    labels = np.load(os.path.join(style.ROOT, COHORT, HEADS[0][0], 'evaluation', 'predictions',
                                  f'fold_{FOLD}_selector_sample.npz'))['labels']
    table['label'] = labels
    full = np.load(os.path.join(style.ROOT, COHORT, 'abmil_nodropout', 'evaluation', 'predictions',
                                f'fold_{FOLD}_random.npz'))
    p_full = dict(zip(full['slide_ids'], full['probs'][int(np.flatnonzero(full['budgets'] == 0)[0])]
                      .mean(1)[np.arange(len(full['labels'])), full['labels']]))
    table['p_full'] = table.slide_id.map(p_full)
    slides = [(pick_correct(table, c).slide_id, cohort.classes[c]) for c in (0, 1)]
    probs = {run: probabilities(run) for run, _ in HEADS}

    extent = (0, THUMBNAIL, THUMBNAIL, 0)
    cell = 1.3
    fig, axes = plt.subplots(len(HEADS) + 1, 4, figsize=(style.DOUBLE, cell * (len(HEADS) + 1) + 0.5),
                             gridspec_kw=dict(wspace=0.05, hspace=0.14, left=0.14, right=0.995,
                                              top=0.955, bottom=0.05))
    print(f'{"head":22s} {"slide":60s} {"label":5s} {"tiles":>6s} {"p(true) at " + str(K):>14s}')
    for j, (slide_id, class_name) in enumerate(slides):
        thumb, _ = ThumbnailCache(cohort, config.cache_dir(style.ROOT, cohort), THUMBNAIL).get(slide_id)
        axes[0][2 * j].imshow(thumb, extent=extent, interpolation='antialiased')
        # Every probability is named by its class: P(ER−) of the ER-negative slide, P(ER+) of the other.
        target = 'P(' + class_name.replace('-', '−') + ')'
        axes[0][2 * j + 1].text(0.05, 0.5, f'{class_name.replace("-", "−")} slide, fold 0\n'
                                f'{target}, full bag: {p_full[slide_id]:.2f}\nsquares: the {K} tiles drawn',
                                transform=axes[0][2 * j + 1].transAxes, ha='left', va='center', fontsize=8)
        axes[0][2 * j].set_title(f'Thumbnail ({class_name.replace("-", "−")})', fontsize=8, pad=3)
    for i, (run, name) in enumerate(HEADS, start=1):
        unet, head, temperature = models(run)
        for j, (slide_id, class_name) in enumerate(slides):
            m = slide_maps(cohort, slide_id, unet, head, temperature, np.random.default_rng([SEED, i, j]))
            ax_s, ax_a = axes[i][2 * j], axes[i][2 * j + 1]
            ax_s.imshow(m['thumb'], extent=extent, interpolation='antialiased')
            ax_s.imshow(m['scores'], extent=extent, interpolation='bilinear')
            ax_s.scatter(m['cx'], m['cy'], s=4, marker='s', facecolors='none', edgecolors='white',
                         linewidths=0.5, zorder=3)
            ax_a.imshow(m['thumb'], extent=extent, interpolation='antialiased')
            ax_a.imshow(m['attention'], extent=extent, interpolation='bilinear')
            p = probs[run][slide_id]
            target = 'P(' + class_name.replace('-', '−') + ')'
            ax_a.text(0.97, 0.04, f'{target}, {K} tiles: {p:.2f}', transform=ax_a.transAxes, ha='right', va='bottom',
                      fontsize=8, color='black',
                      bbox=dict(facecolor='white', edgecolor='none', alpha=0.8, pad=1.5))
            print(f'{name.splitlines()[0]:22s} {slide_id:60s} {class_name:5s} {m["n"]:6d} {p:14.3f}')
            if i == 1:
                ax_s.set_title('(a) U-Net scores' if j == 0 else '(c) U-Net scores', fontsize=8, pad=3)
                ax_a.set_title('(b) Attention' if j == 0 else '(d) Attention', fontsize=8, pad=3)
        axes[i][0].set_ylabel(name, rotation=0, ha='right', va='center', fontsize=8.5, labelpad=6)
    for row in axes:
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.4)
                spine.set_color(FRAME)
    for j in range(2):
        for spine in axes[0][2 * j + 1].spines.values():
            spine.set_visible(False)
    box = axes[-1][1].get_position()
    cax = fig.add_axes([box.x0, box.y0 - 0.025, box.width * 2.1, 0.008])
    style.score_colorbar(fig, cax)
    style.save(fig, 'heads')


if __name__ == '__main__':
    main()
