"""Tile selection strategies for the degradation curves.

A strategy chooses k of the N tiles of a slide from one source of tile scores and one rule,
the top k or a draw without replacement:

- ``random``: k tiles drawn uniformly.
- ``grid``: one tile per cell of a regular lattice over the tissue, with a random origin.
- ``hema_topk``, ``hema_sample``: haematoxylin density of the thumbnail; the draw is
  proportional to the density above the slide's minimum.
- ``attention_topk``, ``attention_sample``: the classifier's attention logits over every
  tile; the draw is proportional to their softmax.
- ``selector_topk``, ``selector_sample``: the selector's scores, computed from the
  thumbnail; the draw is proportional to softmax(s / T), the inference rule of ixtli.

The attention strategies need every tile encoded before any is chosen; they are the upper
reference for a selector. The haematoxylin map is a training-free selector computed from
the same thumbnail the selector reads.
"""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from ixtli.selection import sample_without_replacement

STRATEGIES = {
    'random': ('none', 'sample'),
    'grid': ('coords', 'sample'),
    'hema_topk': ('hema', 'topk'),
    'hema_sample': ('hema', 'sample'),
    'attention_topk': ('attention', 'topk'),
    'attention_sample': ('attention', 'sample'),
    'selector_topk': ('selector', 'topk'),
    'selector_sample': ('selector', 'sample'),
}


def is_stochastic(strategy):
    return STRATEGIES[strategy][1] == 'sample'


def topk_indices(scores, k):
    """Indices of the k highest scores."""
    return np.argpartition(np.asarray(scores), -k)[-k:]


def grid_indices(coords, k, rng):
    """About k tiles spread on a regular lattice over the tissue, one per occupied cell.

    The lattice has roughly square cells, k of them over the bounding box of the tiles,
    and a random origin offset. In each occupied cell the tile nearest the centroid of the
    cell's tiles is taken. Extra cells are thinned at random, and missing tiles are drawn
    uniformly from the rest.
    """
    n = len(coords)
    if k >= n:
        return np.arange(n)
    xy = np.asarray(coords, dtype=np.float64)
    lo = xy.min(0)
    span = np.maximum(xy.max(0) - lo, 1.0)
    ny = max(1, int(round(np.sqrt(k / max(span[0] / span[1], 1e-6)))))
    nx = max(1, int(round(k / ny)))
    off = rng.random(2)
    ix = np.clip(((xy[:, 0] - lo[0]) / span[0] * nx + off[0]).astype(int), 0, nx)
    iy = np.clip(((xy[:, 1] - lo[1]) / span[1] * ny + off[1]).astype(int), 0, ny)
    cell = iy * (nx + 1) + ix
    picked = []
    for c in np.unique(cell):
        m = np.flatnonzero(cell == c)
        d = xy[m] - xy[m].mean(0)
        picked.append(m[np.argmin((d * d).sum(1))])
    picked = np.array(picked)
    if len(picked) > k:
        picked = rng.choice(picked, k, replace=False)
    elif len(picked) < k:
        rest = np.setdiff1d(np.arange(n), picked)
        picked = np.concatenate([picked, rng.choice(rest, k - len(picked), replace=False)])
    return picked


def macenko_stains(rgb, beta=0.15, alpha=1.0):
    """Haematoxylin and eosin vectors of an image by the method of Macenko et al. (2009).

    Parameters
    ----------
    rgb : ndarray [H, W, 3] in [0, 1]
    beta : float
        Optical-density threshold of the tissue pixels.
    alpha : float
        Percentile of the extreme angles.

    Returns
    -------
    ndarray [3, 2] or None
        Unit stain vectors in optical-density space, haematoxylin first; None when the
        image has fewer than 100 tissue pixels.
    """
    od = -np.log(np.clip(rgb.reshape(-1, 3), 1e-6, 1.0))
    od = od[od.sum(1) > beta]
    if len(od) < 100:
        return None
    _, v = np.linalg.eigh(np.cov(od.T))
    v = v[:, [2, 1]]
    for j in (0, 1):
        if v[0, j] < 0:
            v[:, j] *= -1
    phi = np.arctan2(*(od @ v)[:, ::-1].T)
    a, b = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v1 = v @ np.array([np.cos(a), np.sin(a)])
    v2 = v @ np.array([np.cos(b), np.sin(b)])
    he = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
    return he / np.linalg.norm(he, axis=0)


# Ruifrok and Johnston's fixed H&E-DAB matrix, used when a thumbnail has too little tissue
# for a per-slide estimate.
_HED_FROM_RGB = np.linalg.inv(np.array([[0.65, 0.70, 0.29],
                                        [0.07, 0.99, 0.11],
                                        [0.27, 0.57, 0.78]]))


def hematoxylin_map(thumb, grid, sigma=8.0):
    """Haematoxylin concentration of a thumbnail, smoothed and resized to ``grid x grid``.

    The stain vectors are estimated per slide (:func:`macenko_stains`); the concentration
    is the least-squares unmixing of the optical density, smoothed with a Gaussian of
    ``sigma`` thumbnail pixels.

    Parameters
    ----------
    thumb : ndarray of uint8 [H, W, 3]
    grid : int
    sigma : float

    References
    ----------
    Macenko, M. et al. A method for normalizing histology slides for quantitative analysis.
    ISBI 2009.
    Ruifrok, A. C., Johnston, D. A. Quantification of histochemical staining by color
    deconvolution. Analytical and Quantitative Cytology and Histology 23, 291-299, 2001.
    """
    rgb = thumb.astype(np.float32) / 255.0
    od = -np.log(np.clip(rgb, 1e-6, 1.0))
    he = macenko_stains(rgb)
    if he is not None:
        conc = np.linalg.lstsq(he, od.reshape(-1, 3).T, rcond=None)[0].T
        m = np.maximum(conc[:, 0], 0).reshape(od.shape[:2])
    else:
        m = (od.reshape(-1, 3) @ _HED_FROM_RGB).reshape(od.shape)[:, :, 0]
    if sigma > 0:
        m = gaussian_filter(m.astype(np.float32), sigma=sigma, mode='reflect')
    d = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
    if d.shape[-1] != grid:
        d = torch.nn.functional.interpolate(d, size=(grid, grid), mode='bilinear',
                                            align_corners=False)
    return d[0, 0].numpy().astype(np.float64)


def choose(strategy, k, n, rng, scores=None, coords=None, temperature=1.0):
    """Indices of the k tiles a strategy chooses from a slide of n tiles.

    ``scores`` are the source's per-tile scores: attention logits, selector scores or
    haematoxylin density. Attention and selector scores are logits, drawn in proportion to
    their softmax; the density is drawn in proportion to its value above the slide minimum.
    """
    source, rule = STRATEGIES[strategy]
    if k >= n:
        return np.arange(n)
    if source == 'none':
        return rng.choice(n, k, replace=False)
    if source == 'coords':
        return grid_indices(coords, k, rng)
    if rule == 'topk':
        return topk_indices(scores, k)
    if source == 'hema':
        log_w = np.log(scores - scores.min() + 1e-6)
        return sample_without_replacement(log_w, k, rng)
    t = temperature if source == 'selector' else 1.0
    return sample_without_replacement(scores, k, rng, t)
