"""The teaser: one TCGA-BRCA ER test slide through ixtli, drawn from the data, and the numbers.

Left to right, on the slide ``SLIDE`` (test partition of fold 0, ER-positive): the 1024 px
thumbnail; the score map of the fold-0 U-Net of ``ixtli_temp05_seed32`` on it, drawn as
``style.heatmap`` draws it, with an example draw of ``SHOW_K`` tiles marked; the selection, in two lanes; the
frozen tile encoder and the attention MIL model; the prediction, the probability of ER-positive
of ixtli at 64 tiles from the saved predictions. The train lane shows the relaxed top-k: the
soft weights ``w = soft_topk(s / T + Gumbel, k, tau)`` of the slide's tiles against their
rank, with the hard selection of the same draw as a step at k, and four drawn tiles with their
weight as a bar; the dashed arrow over the top is the gradient of the slide loss, which reaches
the U-Net through ``w``. The test lane shows the inference rule, the hard draw of 64 tiles
(``ixtli_experiments.evaluate.strategies.choose``, ``selector_sample``) on the slide and four of them read
from the slide at level 0, the only tiles the encoder sees. Right: the test AUROC of ixtli at 64
tiles on TCGA-BRCA ER with the full bag's beside it, and the ratio of the median seconds per
slide of the full bag to ixtli's on one A100 (``<root>/cost/<style.TIME_SUMMARY>.csv``). The Gumbel
noise of the weights is seeded; every number drawn is printed.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

import style
from ixtli import config
from ixtli.selection import soft_topk
from make_qualitative import COHORT_FILES, FRAME, K, SEED, T, THUMBNAIL, lightened, probabilities, read_tiles, \
    score_slide, selector, tile_centres

COHORT = 'tcga_brca_er'
SLIDE = 'TCGA-D8-A145-01Z-00-DX1.34D4EC27-7FD7-4BE2-95A4-CA521CB5590E'
TAU = 0.3                                       # the initial relaxation temperature of training
TRAIN_K = 64                                    # the largest drawn budget of training, shown in the train lane
SHOW_K = 32                                     # tiles of the example draw drawn on the slide; the numbers are at K
RANKED = 160                                    # tiles of highest score shown in the weight curve
SOFT_RANKS = (0, 40, 70, 120)                   # ranks by weight of the four train-lane tiles
W, H = style.DOUBLE, 1.34                       # inches
PURPLE, DARK, GREY = '#5b4fa8', '#292b31', '#6b6b70'
STROKE, BAND, BOX = '#6b5fb5', '#f4f2fb', '#f4f2fb'
PANEL = 0.68                                    # side of the thumbnail panels, inches
Y0 = 0.15                                       # bottom of the panels; the stage labels sit below
TILE, GAP = 0.18, 0.03                          # side of a tile and the gap between tiles, inches


def auroc(run, strategy, k):
    df = style.metrics(COHORT, run)
    rows = df[(df.strategy == strategy) & (df.k == k)]
    assert len(rows) == 10, (run, strategy, k, len(rows))
    return float(rows.auroc.mean())


def seconds(method):
    t = style.cost(style.TIME_SUMMARY)
    row = t[(t.cohort == COHORT) & (t.device == 'cuda') & (t.method == method)]
    return float(row.total_s_median.iloc[0])


def soft_weights(scores):
    """The relaxed draw of training on the scores: one seeded Gumbel draw and its soft top-k."""
    g = torch.Generator().manual_seed(SEED)
    noise = -torch.log(-torch.log(torch.rand(len(scores), generator=g)))
    with torch.no_grad():
        perturbed = torch.as_tensor(scores / T, dtype=torch.float32) + noise
        return soft_topk(perturbed, TRAIN_K, TAU).numpy(), perturbed.numpy()


class Sheet:
    """Placement in inches on a figure of W x H, from the bottom-left corner."""

    def __init__(self):
        self.fig = plt.figure(figsize=(W, H))

    def axes(self, x, y, w, h):
        ax = self.fig.add_axes([x / W, y / H, w / W, h / H])
        ax.set_xticks([])
        ax.set_yticks([])
        return ax

    def text(self, x, y, s, **kw):
        kw = {'ha': 'center', 'va': 'center', **kw}
        return self.fig.text(x / W, y / H, s, **kw)

    def rect(self, x, y, w, h, **kw):
        self.fig.add_artist(Rectangle((x / W, y / H), w / W, h / H, transform=self.fig.transFigure, **kw))

    def rounded(self, x, y, w, h, **kw):
        self.fig.add_artist(FancyBboxPatch((x / W, y / H), w / W, h / H, transform=self.fig.transFigure,
                                           boxstyle='round,pad=0,rounding_size=0.012', mutation_aspect=W / H, **kw))

    def line(self, xs, ys, **kw):
        self.fig.add_artist(plt.Line2D([x / W for x in xs], [y / H for y in ys], transform=self.fig.transFigure, **kw))

    def chevron(self, x, y, h=0.2):
        """The arrow between stages: a thin grey chevron centred at (x, y)."""
        self.line([x - 0.03, x + 0.03, x - 0.03], [y + h / 2, y, y - h / 2], lw=1.0, color='#9a9a9a')

    def arrow(self, x0, y0, x1, y1, **kw):
        self.fig.add_artist(FancyArrowPatch((x0 / W, y0 / H), (x1 / W, y1 / H), transform=self.fig.transFigure,
                                            arrowstyle='-|>', mutation_scale=5, **kw))


def main():
    style.setup()
    cohort = config.load_cohort(COHORT_FILES[COHORT])
    s = score_slide(cohort, selector(COHORT), SLIDE, np.random.default_rng(SEED), k=SHOW_K)
    w, perturbed = soft_weights(s['scores'])
    by_weight = np.argsort(w)[::-1]
    soft = [int(by_weight[i]) for i in SOFT_RANKS]
    hard = s['drawn'][:4]                                           # highest score first
    tiles = read_tiles(cohort, SLIDE, s['coords'][np.r_[soft, hard]], s['size0'])
    p_pos = float(probabilities(COHORT).set_index('slide_id').loc[SLIDE].p_ixtli)
    full, ours = auroc('abmil_nodropout', 'random', 0), auroc(*style.CURVES['ixtli'], K)
    t_full, t_ours = seconds('every tile'), seconds(f'ixtli k = {K}')
    print(f'{SLIDE}: {len(s["coords"]):,} tiles; soft weights shown {np.round(w[soft], 2).tolist()}, '
          f'{int((w > 0.5).sum())} tiles with w > 0.5, sum of w {w.sum():.1f}; P(ER+) at {K} tiles {p_pos:.3f}')
    print(f'ixtli, {K} tiles: AUROC {ours:.3f}, {t_ours:.2f} s per slide; every tile: AUROC {full:.3f}, '
          f'{t_full:.2f} s per slide; {t_full / t_ours:.1f} times faster')

    sh = Sheet()
    ext = (0, THUMBNAIL, THUMBNAIL, 0)
    cx, cy = tile_centres(s)
    y_mid, y_label = Y0 + PANEL / 2, 0.05
    label = dict(fontsize=7, fontweight='bold', color=DARK)

    # the thumbnail and the score map
    x = 0.04
    ax = sh.axes(x, Y0, PANEL, PANEL)
    ax.imshow(s['thumb'], extent=ext, interpolation='antialiased')
    sh.text(x + PANEL / 2, y_label, 'Thumbnail', **label)
    x += PANEL + 0.07
    sh.chevron(x, y_mid)
    x += 0.07
    ax = sh.axes(x, Y0, PANEL, PANEL)
    ax.imshow(s['thumb'], extent=ext, interpolation='antialiased')
    ax.imshow(style.heatmap(s['scores'], s['gx'], s['gy'], s['smap'].shape[0], dense=s['smap'].astype(np.float64),
                            span=style.tile_span(s['size0'], s['level0'], s['smap'].shape[0])),
              extent=ext, interpolation='bilinear')
    ax.scatter(cx[s['drawn']], cy[s['drawn']], s=5, marker='s', facecolors='none', edgecolors='white', linewidths=0.4)
    sh.text(x + PANEL / 2, y_label, 'U-Net scores', **label)
    x_unet = x + PANEL / 2                                          # where the gradient arrow lands
    x += PANEL + 0.07
    sh.chevron(x, y_mid)
    x += 0.07
    for ax in sh.fig.axes:
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
            sp.set_color(FRAME)

    # the selection: the train lane (relaxed top-k) over the test lane (hard draw)
    x_sel, lane_h = x, 0.37
    y_train, y_test = Y0 + PANEL - lane_h, Y0
    x_plot, plot_w = x_sel + 0.7, 0.34
    x_tiles = x_plot + plot_w + 0.07
    lane_w = x_tiles + 4 * TILE + 3 * GAP + 0.04 - x_sel
    for y in (y_train, y_test):
        sh.rounded(x_sel, y, lane_w, lane_h, lw=0, fc=BAND, zorder=-1)        # behind the axes
    tag = dict(fontsize=6.5, fontweight='bold', color=PURPLE, ha='left', va='top')
    note = dict(fontsize=5.2, color=GREY, ha='left', va='top', linespacing=1.1)
    sh.text(x_sel + 0.04, y_train + lane_h - 0.04, 'Train', **tag)
    sh.text(x_sel + 0.04, y_train + lane_h - 0.14, 'soft top-$k$ weights $w$,\none stage', **note)
    sh.text(x_sel + 0.04, y_test + lane_h - 0.04, 'Test', **tag)
    sh.text(x_sel + 0.04, y_test + lane_h - 0.14, 'hard draw of $k$ tiles,\nonly these read', **note)

    # the weight curve: the soft weights of this draw against the tiles' rank, and the hard draw
    ax = sh.axes(x_plot + 0.06, y_train + 0.07, plot_w - 0.08, lane_h - 0.11)
    rank = np.arange(RANKED)
    ws = w[np.argsort(perturbed)[::-1]][:RANKED]
    ax.fill_between(rank, ws, color=STROKE, alpha=0.18, lw=0)
    ax.plot(rank, ws, color=STROKE, lw=1.0)
    ax.step(rank, (rank < TRAIN_K).astype(float), where='post', color=DARK, lw=0.7, ls=(0, (2.5, 1.5)))
    ax.set_xlim(0, RANKED - 1)
    ax.set_ylim(-0.03, 1.12)
    ax.set_yticks([0, 1])
    ax.set_xticks([TRAIN_K])
    ax.set_xticklabels(['$k$'])
    ax.tick_params(labelsize=5, length=1.2, pad=0.8, width=0.4)
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    ax.text(RANKED * 0.55, 0.3, 'soft', fontsize=5.2, color=PURPLE, ha='left', va='bottom')
    ax.text(TRAIN_K * 0.12, 1.02, 'hard', fontsize=5.2, color=DARK, ha='left', va='bottom')

    # the hard draw on the slide
    side = lane_h - 0.08
    ax = sh.axes(x_plot + (plot_w - side) / 2, y_test + 0.04, side, side)
    ax.imshow(lightened(s['thumb'], 0.55), extent=ext, interpolation='antialiased')
    ax.scatter(cx[s['drawn']], cy[s['drawn']], s=3.2, marker='s', facecolors=STROKE, edgecolors='white', linewidths=0.2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
        sp.set_color(FRAME)

    # four tiles of each lane: with their weight as a bar in the train lane, framed in the test lane
    yt_train, yt_test = y_train + 0.13, y_test + 0.11
    for i, (tile, weight) in enumerate(zip(tiles[:4], w[soft])):
        xi = x_tiles + i * (TILE + GAP)
        ax = sh.axes(xi, yt_train, TILE, TILE)
        ax.imshow(tile, interpolation='antialiased')
        for sp in ax.spines.values():
            sp.set_linewidth(0.3)
            sp.set_color('#d9d9de')
        sh.rect(xi, yt_train - 0.035, TILE, 0.018, lw=0, fc='#e2e0ee')
        sh.rect(xi, yt_train - 0.035, TILE * float(weight), 0.018, lw=0, fc=STROKE)
        sh.text(xi + TILE / 2, yt_train - 0.065, f'$w$ = {weight:.2f}' if i == 0 else f'{weight:.2f}', fontsize=5, color=GREY)
    for i, tile in enumerate(tiles[4:]):
        xi = x_tiles + i * (TILE + GAP)
        ax = sh.axes(xi, yt_test, TILE, TILE)
        ax.imshow(tile, interpolation='antialiased')
        for sp in ax.spines.values():
            sp.set_linewidth(0.9)
            sp.set_color(STROKE)
    sh.text(x_tiles + 2 * TILE + 1.5 * GAP, yt_test - 0.045, '4 of the $k$ tiles, read at 20$\\times$', fontsize=5.3, color=GREY)
    sh.text(x_sel + lane_w / 2, y_label, 'Selected tiles', **label)

    # the gradient of the slide loss, from the soft weights back to the U-Net, over the top
    x_g, y_g = x_plot + plot_w / 2, Y0 + PANEL + 0.1
    dashed = dict(color=STROKE, lw=0.7, ls=(0, (3, 2)))
    sh.line([x_g, x_g], [y_train + lane_h + 0.01, y_g], **dashed)
    sh.line([x_g, x_unet], [y_g, y_g], **dashed)
    sh.arrow(x_unet, y_g, x_unet, Y0 + PANEL + 0.015, **dashed)
    sh.text((x_g + x_unet) / 2, y_g + 0.055, 'the slide loss trains the U-Net through the soft weights',
            fontsize=5.8, color=PURPLE, style='italic')
    x = x_sel + lane_w + 0.07
    sh.chevron(x, y_mid)
    x += 0.07

    # the encoder, the MIL model and the prediction
    box_h, box_y = 0.42, y_mid - 0.21
    x_boxes = x
    for width, title, sub in ((0.54, 'Tile encoder', 'frozen'), (0.54, 'Attention MIL', 'on the $k$ tiles')):
        sh.rounded(x, box_y, width, box_h, lw=0.7, ec=STROKE, fc=BOX)
        sh.text(x + width / 2, y_mid + 0.045, title, fontsize=6.5, fontweight='bold', color=DARK)
        sh.text(x + width / 2, y_mid - 0.075, sub, fontsize=5.6, color=GREY)
        x += width + 0.07
        sh.chevron(x, y_mid)
        x += 0.07
    sh.text((x_boxes + x - 0.16) / 2, y_label, 'Classification from the tiles alone', **label)
    for dy, name, filled in ((0.1, 'ER+', True), (-0.1, 'ER−', False)):
        sh.fig.add_artist(Ellipse(((x + 0.05) / W, (y_mid + dy) / H), 0.08 / W, 0.08 / H, transform=sh.fig.transFigure,
                                  fc=STROKE if filled else 'white', ec=STROKE, lw=0.7))
        sh.text(x + 0.13, y_mid + dy, name, fontsize=6.5, color=DARK, ha='left')
    sh.text(x + 0.01, y_mid - 0.27, f'P(ER+) = {p_pos:.2f}', fontsize=5.6, color=GREY, ha='left')
    x += 0.36

    # the numbers
    blocks = [(f'{ours:.3f}', 'test AUROC', f'every tile: {full:.3f}'),
              (f'{t_full / t_ours:.0f}×', 'faster per slide', f'{t_ours:.1f} s against {t_full:.0f} s')]
    x_num = x + 0.52
    for y, (number, title, sub) in zip((Y0 + PANEL - 0.17, Y0 + 0.17), blocks):
        sh.text(x_num, y, number, fontsize=14, fontweight='bold', color=PURPLE, ha='right')
        sh.text(x_num + 0.06, y + 0.08, title, fontsize=7, fontweight='bold', color=DARK, ha='left')
        sh.text(x_num + 0.06, y - 0.09, sub, fontsize=5.6, color=GREY, ha='left')
    print(f'the numbers start at {x:.2f} in of {W:.3f}')
    style.save(sh.fig, 'teaser')


if __name__ == '__main__':
    main()
