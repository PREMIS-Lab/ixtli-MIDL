"""ixtli in one training step, drawn with a real slide: the figure of the method.

The layout follows classic convolutional-network diagrams: feature maps as stacks of channels,
each stage named in a bracket above it, and a detail panel under each operation, joined to it by
zoom lines. Row (a) is the selector: the thumbnail of a test slide, the U-Net with its ResNet-34
encoder and its decoder, the score map with one score per tile position, and the weighted
sampling, relaxed in training for the three branches of a slide (4 tiles, a budget drawn on
[4, 64], every tile), with its detail: scores, their softmax, the relaxed draw ``w`` and the
three branches on the slide. Row (b) is one training step on that slide: the frozen tile
encoder on every tile, the projection, the gated attention shared by the branches, the weighted
average of each branch with its selection weights, the classifier, and the loss, the mean of
the three cross-entropies plus the alignment term that trains the scores towards the attention
over every tile, the same in the three branches. The parts that exist in training only, the relaxed sampling, the loss
and the alignment path, sit on a tinted background; at inference one hard draw of 64 tiles
replaces them.

The thumbnail, the score map and the tiles are those of one ER-positive test slide of fold 0 of
TCGA-BRCA ER, scored by the fold-0 U-Net of ``ixtli_temp05_seed32``; the branch draws are
relaxed draws of its real scores; the bar charts are illustrations on 16 tiles. The figure is
drawn at twice its printed width (``style.DOUBLE``), so every font size here is twice the
printed one.

The labels are short descriptions; ``--formulas`` draws the same figure with the formulas of
the method in their place, as ``architecture_formulas.pdf``.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, gaussian_filter
from scipy.special import expit

import style
from ixtli import config
from make_qualitative import COHORT_FILES, K, T, read_tiles, score_slide, selector

COHORT = 'tcga_brca_er'
SLIDE = 'TCGA-A2-A0T6-01Z-00-DX1.207A3883-5B41-40EB-95A1-D64C9610650B'   # ER+, test of fold 0
SEED = 32
N_SHOWN = 4                                        # tiles in the stack of row (b)
K2 = 16                                            # the budget of branch 2 in the drawing

INK = '#111111'
FACE, EDGE = '#b4c7e7', '#2f3b52'                  # feature maps
PEACH, PEACH_EDGE = '#fbe3d3', '#8a5a3c'           # operations with parameters
GREEN, GREEN_EDGE = '#70ad47', '#507e32'           # hidden units
RED, RED_EDGE = '#e74c3c', '#b30000'               # outputs
WIRE = '#4472c4'
PANEL_FILL, PANEL_EDGE = '#fafafa', '#c8c8c8'      # detail panels
ZOOM = '#eef1f6'
ALIGN = style.METHODS['ixtli']['color']            # the alignment term
TRAIN_FILL, TRAIN_EDGE, TRAIN_INK = '#f9f9f9', '#4a7fc1', '#2f5f9e'   # the parts of training only: near-white, blue outline
DRAWN = '#00b7eb'                                  # the tiles drawn
ATT = '#6f8fc9'                                    # attention bars
TITLE, LABEL, SMALL, TINY = 17.0, 15.5, 14.5, 14.0   # canvas font sizes: half of them printed

X1, Y1 = 140.0, 81.5                               # canvas in tenths of an inch
WORDS = True                                       # short descriptions in place of the formulas
S_ILL = np.array([0.5, 0.9, 2.1, 2.8, 1.2, 0.4, 0.2, 1.7, 2.5, 3.0, 1.1, 0.6, 0.3, 1.4, 2.2, 0.8])
ATT_ILL = np.array([0.2, 0.5, 1.4, 2.2, 0.6, 0.1, 0.0, 1.0, 1.9, 2.6, 0.4, 0.3, 0.1, 0.8, 1.6, 0.2])



# Quadraat Sans has no arrow glyph; mathtext draws it from its fallback font.
ARROW = r'$\rightarrow$'


def W(formula, words):
    """The short description, or the formula when the figure is drawn with ``--formulas``."""
    return words if WORDS else formula

def overlay(ex):
    """The thumbnail with the U-Net's score map on its tissue, as CLAM draws its heatmaps."""
    grid = ex['smap'].shape[0]
    rgba = style.heatmap(ex['scores'], ex['gx'], ex['gy'], grid, dense=ex['smap'].astype(np.float64),
                         span=style.tile_span(ex['size0'], ex['level0'], grid))
    return style.blend(ex['thumb'], rgba)


def soft_weights(s, k, tau=0.3, seed=0, scale=1.0):
    """Relaxed top-k weights of Gumbel-perturbed scores, sigmoid((s + g + mu) / tau) with sum k,
    and the hard top-k mask of the same perturbed scores."""
    st = s + np.random.default_rng(seed).gumbel(size=len(s)) * scale
    top = np.zeros(len(s), bool)
    top[np.argsort(-st)[:k]] = True
    lo, hi = -st.max() - 50 * tau, -st.min() + 50 * tau
    for _ in range(100):
        mu = (lo + hi) / 2
        lo, hi = (mu, hi) if expit((st + mu) / tau).sum() < k else (lo, mu)
    return st, expit((st + mu) / tau), top


# ---------------------------------------------------------------------------- primitives

def text(ax, x, y, s, size=LABEL, ha='center', va='top', colour=INK, **kw):
    return ax.text(x, y, s, ha=ha, va=va, fontsize=size, color=colour, zorder=7, **kw)


def arrow(ax, p, q, colour=INK, lw=1.1, ls='-'):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', color=colour, lw=lw, ls=ls,
                                                    shrinkA=0, shrinkB=0))


def stack(ax, fx, fy, side, n, d=0.22, image=None):
    """Channels as a stack of squares, the front one with its lower-left corner at (fx, fy)."""
    for i in range(n - 1, 0, -1):
        ax.add_patch(Rectangle((fx - i * d, fy + i * d), side, side, facecolor=FACE,
                               edgecolor=EDGE, lw=0.5, zorder=2))
    if image is not None:
        ax.imshow(image, extent=(fx, fx + side, fy, fy + side), zorder=3, interpolation='lanczos')
        ax.add_patch(Rectangle((fx, fy), side, side, fill=False, edgecolor=EDGE, lw=0.7, zorder=4))
    else:
        ax.add_patch(Rectangle((fx, fy), side, side, facecolor=FACE, edgecolor=EDGE, lw=0.5,
                               zorder=2))
    return dict(left=fx - (n - 1) * d, right=fx + side, bottom=fy, top=fy + side + (n - 1) * d,
                cx=fx + side / 2, cy=fy + side / 2, fx=fx, fy=fy, side=side)


def brace(ax, x0, x1, y, h=1.5, lw=1.4):
    """Curly brace opening downwards over [x0, x1], its tip at y + h."""
    t = np.linspace(0, (x1 - x0) / 2, 200)
    half = 1 / (1 + np.exp(-1.6 * t)) + 1 / (1 + np.exp(-1.6 * (t - t[-1])))
    half = (half - half[0]) / (half[-1] - half[0])
    xs = np.concatenate([x0 + t, x1 - t[::-1]])
    ys = y + h * np.concatenate([half, half[::-1]])
    ax.plot(xs, ys, color=INK, lw=lw, solid_capstyle='round', zorder=5)
    return (x0 + x1) / 2, y + h


def block(ax, x0, x1, yc, h, title, sub, face=PEACH, edge=EDGE, title_size=LABEL, sub_size=SMALL):
    """A component with parameters, as a rounded block with a title and one line below it."""
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle='round,pad=0,rounding_size=0.9',
                                facecolor=face, edgecolor=edge, lw=1.0, zorder=6))
    text(ax, (x0 + x1) / 2, yc + h * 0.18, title, title_size, va='center', fontweight='bold')
    text(ax, (x0 + x1) / 2, yc - h * 0.24, sub, sub_size, va='center', colour='#333333')
    return dict(left=x0, right=x1, top=yc + h / 2, bottom=yc - h / 2, cx=(x0 + x1) / 2, cy=yc)


def panel(ax, x, y, w, h, fill=PANEL_FILL, edge=PANEL_EDGE):
    """Light box grouping the parts of one operation."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.0',
                                facecolor=fill, edgecolor=edge, lw=1.0 if edge == TRAIN_EDGE else 0.8,
                                zorder=0.5))


def zoom(ax, blk, x0, x1, top, fill=ZOOM):
    """Zoom lines from a block's bottom edge to the top corners of its detail panel."""
    ax.add_patch(Polygon([(blk['left'] + 0.5, blk['bottom']), (blk['right'] - 0.5, blk['bottom']),
                          (x1, top), (x0, top)], closed=True, facecolor=fill, edgecolor='none',
                         zorder=0.3))
    for xa, xb in ((blk['left'] + 0.5, x0), (blk['right'] - 0.5, x1)):
        ax.plot([xa, xb], [blk['bottom'], top], color='#9aa3ad', lw=0.8, ls=(0, (3, 2)), zorder=0.4)


def vectors(ax, x0, yc, n, w, h, d2=0.4):
    """Feature vectors of several tiles as a stack of bars."""
    fx, fy = x0 + (n - 1) * d2, yc - h / 2 - (n - 1) * d2 / 2
    for i in range(n - 1, -1, -1):
        ax.add_patch(Rectangle((fx - i * d2, fy + i * d2), w, h, facecolor=FACE, edgecolor=EDGE,
                               lw=0.5, zorder=2))
    return dict(left=fx - (n - 1) * d2, right=fx + w, bottom=fy, top=fy + h + (n - 1) * d2,
                cx=fx + w / 2, cy=fy + h / 2)


def tile_stack(ax, tiles, x0, yc, side, d=0.55):
    n = len(tiles)
    fx, fy = x0 + (n - 1) * d, yc - side / 2 - (n - 1) * d / 2
    for i in range(n - 1, -1, -1):
        z = 3 + (n - i) * 0.01
        ax.imshow(tiles[i], extent=(fx - i * d, fx - i * d + side, fy + i * d, fy + i * d + side),
                  zorder=z)
        ax.add_patch(Rectangle((fx - i * d, fy + i * d), side, side, fill=False, edgecolor=EDGE,
                               lw=0.6, zorder=z))
    return dict(left=fx - (n - 1) * d, right=fx + side, bottom=fy, top=fy + side + (n - 1) * d,
                cx=fx + side / 2, cy=fy + side / 2)


def wires(ax, a, b, alpha=0.4):
    for p in a:
        for q in b:
            ax.plot([p[0], q[0]], [p[1], q[1]], color=WIRE, lw=0.45, alpha=alpha, zorder=3)


def units(ax, x, ys, colour, edge, r=0.8):
    for y in ys:
        ax.add_patch(plt.Circle((x, y), r, facecolor=colour, edgecolor=edge, lw=0.9, zorder=6))


def row_vector(ax, x0, yc, n=6, cw=1.1, ch=1.4):
    """A slide vector drawn as a row of cells."""
    for i in range(n):
        ax.add_patch(Rectangle((x0 + i * cw, yc - ch / 2), cw, ch, facecolor=FACE, edgecolor=EDGE,
                               lw=0.6, zorder=4))
    return dict(left=x0, right=x0 + n * cw, top=yc + ch / 2, bottom=yc - ch / 2, cx=x0 + n * cw / 2,
                cy=yc)


def mini_bars(ax, x0, y0, w, h, vals, colours, vmax, outline=None):
    """A small bar chart with its baseline; ``outline`` marks bars with a dashed frame."""
    bw = w / len(vals)
    for i, v in enumerate(vals):
        ax.add_patch(Rectangle((x0 + i * bw + 0.12 * bw, y0), 0.76 * bw, h * max(v, 0) / vmax,
                               facecolor=colours[i], edgecolor='none', zorder=6))
        if outline is not None and outline[i]:
            ax.add_patch(Rectangle((x0 + i * bw + 0.06 * bw, y0), 0.88 * bw, h, fill=False,
                                   edgecolor=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=7))
    ax.plot([x0, x0 + w], [y0, y0], color=INK, lw=0.7, zorder=7)


def chart_row(ax, x0, y0, charts, cw, ch, gap, label_size=SMALL):
    """Small bar charts side by side, joined by the operator strings between them."""
    x = x0
    for item in charts:
        if isinstance(item, str):
            text(ax, x + gap / 2, y0 + ch / 2, item, LABEL, va='center')
            x += gap
            continue
        lab, vals, cols, vmax, outline = item
        mini_bars(ax, x, y0, cw, ch, vals, cols, vmax, outline)
        if lab:
            text(ax, x + cw / 2, y0 + ch + 0.5, lab, label_size, va='bottom')
        x += cw
    return x


def gated_schematic(ax, x, y, s=0.72):
    """h_i -> tanh(V h_i) and sigma(U h_i) -> elementwise product -> w_a^T -> a_i."""
    text(ax, x, y, W('$h_i$', 'h'), SMALL, va='center')
    wg = W(10.5, 9.5) * s                             # the two gates; their words are shorter
    d = 10.5 * s - wg                                 # everything after them moves left by this
    for t, yy in ((W(r'$\tanh(V h_i)$', 'tanh'), y + 2.4 * s), (W(r'$\sigma(U h_i)$', 'sigmoid'), y - 2.4 * s)):
        ax.add_patch(Rectangle((x + 3.0 * s, yy - 1.3 * s), wg, 2.6 * s, facecolor=PEACH,
                               edgecolor=PEACH_EDGE, lw=0.8, zorder=6))
        text(ax, x + 3.0 * s + wg / 2, yy, t, TINY, va='center')
        arrow(ax, (x + 1.5 * s, y), (x + 3.0 * s, yy), lw=0.8)
        arrow(ax, (x + 13.5 * s - d, yy), (x + 16.0 * s - d, y), lw=0.8)
    text(ax, x + 17.1 * s - d, y, W(r'$\odot$', '×'), LABEL, va='center')
    arrow(ax, (x + 18.3 * s - d, y), (x + 20.2 * s - d, y), lw=0.8)
    wl = W(5.4, 8.2) * s                              # the last linear layer, wider for its word
    ax.add_patch(Rectangle((x + 20.2 * s - d, y - 1.3 * s), wl, 2.6 * s, facecolor=PEACH,
                           edgecolor=PEACH_EDGE, lw=0.8, zorder=6))
    text(ax, x + 20.2 * s - d + wl / 2, y, W(r'$w_a^{\top}$', 'linear'), TINY, va='center')
    arrow(ax, (x + 20.2 * s - d + wl, y), (x + 22.6 * s - d + wl, y), lw=0.8)
    text(ax, x + 23.2 * s - d + wl, y, W('$a_i$', 'attention'), TINY, ha='left', va='center')


def slide_overlay(ax, ex, x0, y0, size, w=None, colour=DRAWN):
    """The slide's tissue, cropped to its tiles, with each tile marked by its weight ``w``; with
    ``w`` None (every tile, weight 1) the tissue is filled."""
    gx, gy, grid = ex['gx'], ex['gy'], ex['smap'].shape[0]
    c0, r0 = max(gx.min() - 4, 0), max(gy.min() - 4, 0)
    side = max(gx.max() + 5 - c0, gy.max() + 5 - r0)
    f = ex['thumb'].shape[0] / grid
    pad = int(side * f) + 1
    thumb = np.pad(ex['thumb'], ((0, pad), (0, pad), (0, 0)), constant_values=255)
    crop = thumb[int(r0 * f):int((r0 + side) * f), int(c0 * f):int((c0 + side) * f)]
    grey = crop.astype(float).mean(axis=2, keepdims=True).repeat(3, axis=2) / 255.0
    ax.imshow(0.45 + 0.55 * grey, extent=(x0, x0 + size, y0, y0 + size), zorder=3)
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, edgecolor=EDGE, lw=0.6, zorder=5))
    px = x0 + (gx - c0 + 0.5) / side * size
    py = y0 + size - (gy - r0 + 0.5) / side * size
    if w is None:
        mask = np.zeros((side, side), dtype=bool)
        cx, cy = gx - c0, gy - r0
        ok = (cx >= 0) & (cx < side) & (cy >= 0) & (cy < side)
        mask[cy[ok], cx[ok]] = True
        mask = binary_fill_holes(binary_closing(binary_dilation(mask, iterations=1), iterations=2))
        fill = np.zeros((side, side, 4))
        fill[..., :3] = to_rgb(colour)
        fill[..., 3] = 0.45 * np.clip(gaussian_filter(mask.astype(float), 0.8), 0, 1)
        ax.imshow(fill, extent=(x0, x0 + size, y0, y0 + size), zorder=4, interpolation='bilinear')
    else:
        m = w > 0.1
        rgba = np.tile(np.array(plt.matplotlib.colors.to_rgba(colour)), (int(m.sum()), 1))
        rgba[:, 3] = np.clip(w[m], 0.35, 1.0)
        ax.scatter(px[m], py[m], s=7, color=rgba, edgecolors='white', linewidths=0.3, zorder=4)


# ---------------------------------------------------------------------------- the figure

def main():
    global WORDS
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--formulas', action='store_true',
                   help='the formulas in place of the short descriptions, as architecture_formulas.pdf')
    WORDS = not p.parse_args().formulas
    style.setup()
    cohort = config.load_cohort(COHORT_FILES[COHORT])
    ex = score_slide(cohort, selector(COHORT), SLIDE, np.random.default_rng(SEED))
    tiles = read_tiles(cohort, SLIDE, ex['coords'][ex['drawn'][:N_SHOWN]], ex['size0'])
    n = len(ex['coords'])
    print(f'{SLIDE}: {n:,} tiles, scores from {ex["scores"].min():.2f} to {ex["scores"].max():.2f}')

    fig = plt.figure(figsize=(X1 / 10, Y1 / 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, X1); ax.set_ylim(0, Y1); ax.set_aspect('equal'); ax.axis('off')
    hb = 7.0

    def stacked(x0, x1, yc, title, sub):
        """A block drawn as a stack of three cards, one per branch."""
        for dd in (1.2, 0.6):
            ax.add_patch(FancyBboxPatch((x0 + dd, yc - hb / 2 + dd), x1 - x0, hb,
                                        boxstyle='round,pad=0,rounding_size=0.9', facecolor=TRAIN_FILL,
                                        edgecolor=TRAIN_EDGE, lw=0.8, zorder=5))
        blk = block(ax, x0, x1, yc, hb, title, sub, face=TRAIN_FILL, edge=TRAIN_EDGE)
        text(ax, x1 + 2.2, yc + hb / 2 + 1.2, '×3', SMALL, ha='left', va='center', fontweight='bold')
        return blk

    def triple(xa, xb, y, label):
        """Three parallel arrows, one per branch."""
        for dy in (1.3, 0.0, -1.3):
            arrow(ax, (xa, y + dy), (xb, y + dy), lw=1.0)
        text(ax, (xa + xb) / 2, y + 2.0, label, SMALL, va='bottom')

    def node(x, y, s, r=1.6, size=SMALL):
        ax.add_patch(plt.Circle((x, y), r, facecolor='white', edgecolor=INK, lw=1.0, zorder=6))
        text(ax, x, y, s, size, va='center')

    def tag(x, y, ha='right'):
        text(ax, x, y, 'training only', SMALL, ha=ha, va='top', colour=TRAIN_INK, fontstyle='italic')

    # ---- row (a): the selector ----
    ya = 68.5
    text(ax, 1.5, Y1 - 0.7, '(a)  Selector: a U-Net scores the thumbnail',
         TITLE, ha='left', fontweight='bold')
    side = 11.0
    inp = stack(ax, 2.0, ya - side / 2, side, 1, image=ex['thumb'])
    text(ax, inp['cx'], inp['bottom'] - 0.8, 'thumbnail\n1024 px', SMALL)

    enc_spec = [(5.0, 3), (4.2, 3), (3.5, 4), (2.9, 4), (2.3, 5)]
    dec_spec = [(2.9, 4), (3.5, 4), (4.2, 3), (5.0, 3)]
    d, gap = 0.22, 0.55
    x = inp['right'] + 3.5
    enc, dec = [], []
    for group, spec in ((enc, enc_spec), (dec, dec_spec)):
        for s_, m in spec:
            st = stack(ax, x + (m - 1) * d, ya - s_ / 2 - (m - 1) * d / 2, s_, m, d)
            group.append(st)
            x = st['right'] + gap
        x += 1.0
    # Skip connections as nested brackets just above the stacks, the outermost pair highest, so
    # that they neither cross each other nor reach the braces.
    top = max(st['top'] for st in enc + dec)
    for i, (e, dd) in enumerate(zip(enc[:4], dec[::-1])):
        y_k = top + 0.4 + (3 - i) * 0.42
        ax.plot([e['cx'], e['cx'], dd['cx']], [e['top'] + 0.1, y_k, y_k], color='#9a9a9a', lw=0.8,
                zorder=1, solid_joinstyle='miter')
        ax.add_patch(FancyArrowPatch((dd['cx'], y_k), (dd['cx'], dd['top'] + 0.05), arrowstyle='-|>',
                                     mutation_scale=5, color='#9a9a9a', lw=0.8, zorder=1,
                                     shrinkA=0, shrinkB=0))
    arrow(ax, (inp['right'] + 0.4, ya), (enc[0]['left'] - 0.3, ya))
    y_brace = top + 0.4 + 3 * 0.42 + 0.5
    for x0, x1, lab in ((enc[0]['left'] - 0.3, enc[-1]['right'] + 0.3, 'ResNet-34 encoder'),
                        (dec[0]['left'] - 0.3, dec[-1]['right'] + 0.3, 'U-Net decoder')):
        bx, by = brace(ax, x0, x1, y_brace)
        text(ax, bx, by + 0.4, lab, LABEL, va='bottom', fontweight='bold')
    text(ax, (enc[0]['left'] + dec[-1]['right']) / 2, enc[0]['bottom'] - 0.8,
         'ImageNet weights, trained with the head', SMALL, colour='#444444')

    sm = stack(ax, dec[-1]['right'] + 3.0, ya - side / 2, side, 1, image=overlay(ex))
    arrow(ax, (dec[-1]['right'] + 0.4, ya), (sm['left'] - 0.3, ya))
    bx, by = brace(ax, sm['left'] - 0.3, sm['right'] + 0.3, sm['top'] + 0.4)
    text(ax, bx, by + 0.4, 'score map $s$', LABEL, va='bottom', fontweight='bold')
    text(ax, sm['cx'], sm['bottom'] - 0.8, f'336 × 336\n{n:,} tiles', SMALL)

    # the sampling, relaxed in training for the three branches, with its detail below
    ys = ya + 1.5
    bS = stacked(80.0, 128.0, ys, 'Weighted sampling, relaxed',
                 W(r'branch 1: $k = 4$; 2: $k \sim \log U[4, 64]$; 3: every tile',
                   'branch 1: 4 tiles; 2: random k, 4 to 64; 3: every tile'))
    arrow(ax, (sm['right'] + 0.4, ys), (bS['left'] - 0.3, ys))
    p1x0, p1x1, p1t, p1b = 78.0, X1 - 1.0, bS['bottom'] - 2.0, 46.0
    zoom(ax, bS, p1x0, p1x1, p1t, fill=TRAIN_FILL)
    panel(ax, p1x0, p1b, p1x1 - p1x0, p1t - p1b, fill=TRAIN_FILL, edge=TRAIN_EDGE)
    tag(p1x1 - 0.8, p1t - 0.3)
    st_ill, w_ill, top_ill = soft_weights(S_ILL / T, 4, tau=0.3, seed=3, scale=0.7)
    p_ill = np.exp(S_ILL / T) / np.exp(S_ILL / T).sum()
    grey = ['#9aa3ad'] * 16
    cw, ch, cgap = 6.5, 4.0, 2.6
    x_ch = chart_row(ax, p1x0 + 1.5, 55.0,
                     [(W('scores $s$', 'scores'), S_ILL, grey, S_ILL.max(), None), ARROW,
                      (W('softmax$(s / T)$', 'sampling\nprob.'), p_ill, grey, p_ill.max(), None), ARROW,
                      (W('relaxed $w$', 'relaxed\ndraw $w$'), w_ill, [DRAWN] * 16, 1.0, top_ill)], cw, ch, cgap)
    for j, t_ in enumerate([W(r'$w_i = \sigma((\tilde{s}_i + \mu) / \tau)$, $\sum_i w_i = k$', 'weights sum to k'),
                            'frames: the hard draw',
                            W(r'$\tau$ annealed from 0.3 to 0.03', 'new noise per branch')]):
        text(ax, p1x0 + 1.5, 54.0 - j * 2.7, t_, TINY, ha='left', colour='#555555')
    lanes = [('branch 1', W('$k = 4$', '4 tiles'), soft_weights(ex['scores'], 4, tau=0.05, seed=11)[1], ''),
             ('branch 2', W('$k$ drawn', 'random k'), soft_weights(ex['scores'], K2, tau=0.05, seed=12)[1],
              W(f'here $k = {K2}$', f'k = {K2} here')),
             ('branch 3', 'every tile', None, W('$w = 1$', 'all w = 1'))]
    size = 8.0
    for j, (name, kk, w, note) in enumerate(lanes):
        xo = x_ch + 2.0 + j * (size + 2.5)
        slide_overlay(ax, ex, xo, 48.5, size, w)
        text(ax, xo + size / 2, 57.2, f'{name}\n{kk}', TINY, va='bottom', fontweight='bold')
        text(ax, xo + size / 2, 47.9, note, TINY, colour='#555555')

    # ---- row (b): one training step ----
    yb = 34.0
    text(ax, 1.5, 44.0, '(b)  One training step, three branches', TITLE,
         ha='left', fontweight='bold')
    tl = tile_stack(ax, tiles, 2.5, yb, side=6.5)
    text(ax, tl['cx'], tl['bottom'] - 0.8, W('every tile, $N$', 'every tile'), SMALL)
    cb = block(ax, tl['right'] + 2.0, tl['right'] + 16.2, yb, hb, 'CONCH v1.5', 'frozen')
    arrow(ax, (tl['right'] + 0.3, yb), (cb['left'] - 0.3, yb))
    fv = vectors(ax, cb['right'] + 2.5, yb, 5, 1.4, 5.5)
    arrow(ax, (cb['right'] + 0.3, yb), (fv['left'] - 0.3, yb))
    text(ax, fv['cx'], fv['top'] + 0.5, W('$x$: $N$ × 768', 'N × 768'), TINY, va='bottom')
    hv = vectors(ax, fv['right'] + 5.3, yb, 5, 1.4, 4.4)
    # Three inputs to two outputs: a few spaced wires read as a dense layer without the moiré
    # that a full grid of thin lines makes.
    wires(ax, [(fv['right'], fv['bottom'] + y) for y in (1.0, 2.75, 4.5)],
          [(hv['left'], hv['bottom'] + y) for y in (2.5, 4.4)], alpha=0.55)
    text(ax, hv['cx'], hv['top'] + 0.5, W('$h$: $N$ × 512', 'N × 512'), TINY, va='bottom')
    text(ax, (fv['right'] + hv['left']) / 2, fv['bottom'] - 0.8, W('FC + ReLU', 'linear + ReLU'), TINY, colour='#444444')
    bA = block(ax, hv['right'] + 3.0, hv['right'] + 23.0, yb, hb, 'Gated attention', W('$a_i$ for every tile', 'one value $a_i$ per tile'))
    arrow(ax, (hv['right'] + 0.4, yb), (bA['left'] - 0.3, yb))
    text(ax, bA['cx'] + 2.0, bA['top'] + 0.5, 'shared by the 3 branches', TINY, va='bottom', colour='#444444')
    bG = block(ax, bA['right'] + 3.5, bA['right'] + 27.5, yb, hb, 'Weighted average',
               W(r'$\alpha^{(b)} \propto e^{a} w^{(b)}$, $M^{(b)} = \sum \alpha^{(b)} h$', 'attention × selection'))
    arrow(ax, (bA['right'] + 0.3, yb), (bG['left'] - 0.3, yb))
    text(ax, (bA['right'] + bG['left']) / 2, yb + 0.7, W('$a$', 'a'), SMALL, va='bottom')
    xm = bG['right'] + 4.5
    mv = []
    for j, dy in enumerate((4.0, 0.0, -4.0)):
        v = row_vector(ax, xm, yb + dy)
        arrow(ax, (bG['right'] + 0.3, yb + dy * 0.35), (v['left'] - 0.3, yb + dy), lw=0.9)
        mv.append(v)
    text(ax, mv[0]['cx'], mv[0]['top'] + 0.15, W('$M^{(b)}$: 512 each', '512 each'), TINY, va='bottom')
    kx0 = mv[0]['right'] + 4.0
    hx, ox = kx0 + 2.5, kx0 + 8.5
    hys = [yb + 3.8, yb + 1.9, yb, yb - 1.9, yb - 3.8]
    for v, ye in zip(mv, (yb + 1.9, yb, yb - 1.9)):
        arrow(ax, (v['right'] + 0.3, v['cy']), (hx - 1.0, ye), lw=0.8)
    oys = [yb + 1.4, yb - 1.4]
    units(ax, hx, hys, GREEN, GREEN_EDGE, r=0.7)
    units(ax, ox, oys, RED, RED_EDGE, r=0.9)
    wires(ax, [(hx + 0.7, y) for y in hys], [(ox - 0.9, y) for y in oys], alpha=0.55)
    for y, t_ in zip(oys, ('ER−', 'ER+')):
        text(ax, ox + 1.2, y, t_, SMALL, ha='left', va='center', fontweight='bold')
    text(ax, (hx + ox) / 2 + 1.5, yb + 5.6, 'Classifier', LABEL, va='bottom', fontweight='bold')
    bL = block(ax, 123.0, X1 - 1.0, yb, hb, 'Loss', W(r'mean CE + $\lambda$ alignment', 'CE + $\lambda$ alignment'), face=TRAIN_FILL,
               edge=TRAIN_EDGE)
    triple(ox + 6.3, bL['left'] - 0.3, yb, W(r'$\hat{y}^{(b)}$', r'$\hat{y}$'))

    # the selection weights of the three branches, from the sampling detail into the average
    yo, xo = yb + 8.5, p1x0 + 6.0
    for dy, dx in ((1.0, -1.0), (0.0, 0.0), (-1.0, 1.0)):
        ax.plot([xo - dx, xo - dx, bG['left'] + 4.0 + dx, bG['left'] + 4.0 + dx],
                [p1b, yo + dy, yo + dy, bG['top'] + 0.9], color=PEACH_EDGE, lw=1.0, zorder=1)
        arrow(ax, (bG['left'] + 4.0 + dx, bG['top'] + 1.0), (bG['left'] + 4.0 + dx, bG['top'] + 0.1),
              colour=PEACH_EDGE, lw=1.0)
    text(ax, xo + 2.5, yo + 1.3, W(r'selection weights $w^{(b)}$', 'selection weights $w$ of the 3 branches'), TINY, ha='left', va='center',
         colour=PEACH_EDGE)
    # attention alignment: from the loss back to the score map, between it and the sampling detail
    xr, y_al, xv = X1 - 0.5, yb + 11.0, sm['right'] + 2.1
    ax.plot([bL['right'], xr, xr, xv, xv], [yb, yb, y_al, y_al, sm['cy'] - 3.0], color=ALIGN, lw=1.3,
            ls=(0, (5, 3)), zorder=1)
    arrow(ax, (xv, sm['cy'] - 3.0), (sm['right'] + 0.4, sm['cy'] - 3.0), colour=ALIGN, lw=1.3)
    text(ax, xr - 1.0, y_al - 0.6, 'attention alignment', SMALL, ha='right', colour=ALIGN,
         fontstyle='italic')

    # ---- detail panels of row (b) ----
    zt, zb = yb - hb / 2 - 3.5, 1.0

    # attention
    z2x0, z2x1 = 29.0, 61.0
    # The zoom lands right of the panel's corner, so that its left line passes right of the
    # 'linear + ReLU' label under the wires.
    zoom(ax, bA, z2x0 + 10.0, z2x1, zt)
    panel(ax, z2x0, zb, z2x1 - z2x0, zt - zb)
    text(ax, z2x0 + 2.0, zt - 1.2, W(r'$h_i = \mathrm{ReLU}(W_h x_i)$', f'tile {ARROW} linear + ReLU {ARROW} h'), SMALL, ha='left', colour='#444444')
    gated_schematic(ax, z2x0 + W(3.0, 1.5), zt - 8.5)
    sa = np.exp(ATT_ILL) / np.exp(ATT_ILL).sum()
    chart_row(ax, z2x0 + 12.0, zt - 20.5, [(W('softmax$(a)$ over every tile', 'attention over every tile'), sa, [ATT] * 16, sa.max(), None)],
              12.0, 4.0, 0.0, label_size=TINY)

    # weighted average, one row per branch
    z3x0, z3x1 = 62.0, 102.0
    zoom(ax, bG, z3x0, z3x1, zt)
    panel(ax, z3x0, zb, z3x1 - z3x0, zt - zb)
    ws = [w_ill, soft_weights(S_ILL / T, 8, tau=0.3, seed=5, scale=0.7)[1], np.ones(16)]
    names = [W('branch 1\n$k = 4$', 'branch 1\n4 tiles'), W('branch 2\n$k$ drawn', 'branch 2\nrandom k'),
             'branch 3\nevery tile']
    for j, (wb, nm) in enumerate(zip(ws, names)):
        al = np.exp(ATT_ILL) * wb
        al = al / al.sum()
        yrow = zt - 7.0 - j * 7.2
        text(ax, z3x0 + 1.2, yrow + 1.8, nm, TINY, ha='left', va='center', fontweight='bold')
        lab = (lambda t_: t_) if j == 0 else (lambda t_: '')
        chart_row(ax, z3x0 + 11.0, yrow,
                  [(lab(W('softmax$(a)$', 'attention')), sa, [ATT] * 16, sa.max(), None), '×',
                   (lab(W('$w^{(b)}$', 'selection')), wb, [DRAWN] * 16, 1.0, None), '=',
                   (lab(W(r'$\alpha^{(b)}$', 'tile weights')), al, [EDGE] * 16, al.max(), None)], 7.5, 3.6, 2.0,
                  label_size=TINY)

    # the loss
    z4x0, z4x1 = 104.0, X1 - 1.0
    zoom(ax, bL, z4x0, z4x1, zt, fill=TRAIN_FILL)
    panel(ax, z4x0, zb, z4x1 - z4x0, zt - zb, fill=TRAIN_FILL, edge=TRAIN_EDGE)
    tag(z4x1 - 0.8, zt - 0.3)
    ce_y = [zt - 4.0, zt - 7.4, zt - 10.8]
    notes = [W('$k = 4$', '4 tiles'), W('$k$ drawn', 'random k'), 'every tile']
    mean_x, mean_y, r_mean = z4x0 + W(22.5, 21.0), ce_y[1], W(1.9, 2.7)
    for j, yy in enumerate(ce_y):
        if WORDS:
            text(ax, z4x0 + 1.5, yy, f'CE, {notes[j]}', SMALL, ha='left', va='center')
        else:
            text(ax, z4x0 + 1.5, yy, r'$\mathrm{CE}(\hat{y}^{(%d)}, y)$' % (j + 1), SMALL, ha='left', va='center')
            text(ax, z4x0 + 12.3, yy, notes[j], TINY, ha='left', va='center', colour='#555555')
        ax.plot([z4x0 + W(18.8, 15.9), mean_x - r_mean + 0.2], [yy, mean_y], color=INK, lw=0.8, zorder=5)
    node(mean_x, mean_y, W(r'$\frac{1}{3}\Sigma$', 'mean'), r=r_mean, size=TINY)
    y_ln = zt - 14.0
    text(ax, z4x0 + 1.5, y_ln, W(r'$L_{\mathrm{align}} = -\sum_i \mathrm{softmax}(a)_i\, \log\, \mathrm{softmax}(s)_i$',
      'alignment: scores imitate'),
         SMALL, ha='left', va='center', colour=ALIGN)
    text(ax, z4x0 + 1.5, y_ln - 2.9, W('$a$: attention over every tile, detached', 'attention over every tile, detached'), TINY,
         ha='left', va='center', colour=ALIGN)
    plus_x, plus_y = z4x1 - 3.0, y_ln - 6.0
    node(plus_x, plus_y, '+', r=1.4, size=LABEL)
    # The classification loss runs from the mean to the sum, its name over the line.
    ax.plot([mean_x + r_mean, plus_x, plus_x], [mean_y, mean_y, plus_y + 1.4], color=INK, lw=0.8, zorder=5)
    text(ax, (mean_x + r_mean + plus_x) / 2, mean_y + 0.3, W(r'$L_{\mathrm{cls}}$', 'classif.'), SMALL, va='bottom')
    xl = z4x0 + 24.0
    ax.plot([xl, xl, plus_x - 1.4], [y_ln - 4.2, plus_y, plus_y], color=ALIGN, lw=0.8, zorder=5)
    text(ax, (xl + plus_x) / 2, plus_y + 0.4, W(r'$\times\lambda$', r'$\times\lambda$'), TINY, va='bottom', colour=ALIGN)
    y_tot = plus_y - 3.3
    arrow(ax, (plus_x, plus_y - 1.4), (plus_x, y_tot + 1.5), lw=0.8)
    tt = text(ax, plus_x + 1.0, y_tot, W(r'$L = L_{\mathrm{cls}} + \lambda\, L_{\mathrm{align}}$,  $\lambda = 1$', 'total = CE + alignment'),
              SMALL, ha='right', va='center')
    fig.canvas.draw()
    bb = tt.get_window_extent(renderer=fig.canvas.get_renderer()).transformed(ax.transData.inverted())
    ax.add_patch(FancyBboxPatch((bb.x0 - 0.6, bb.y0 - 0.5), bb.width + 1.2, bb.height + 1.0,
                                boxstyle='round,pad=0,rounding_size=0.5', facecolor='white',
                                edgecolor=PEACH_EDGE, lw=0.8, zorder=6))

    style.save(fig, 'architecture' if WORDS else 'architecture_formulas')


if __name__ == '__main__':
    main()
