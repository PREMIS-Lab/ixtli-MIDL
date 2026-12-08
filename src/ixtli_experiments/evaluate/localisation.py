"""Lesion localisation: the share of the tiles a strategy chooses that lie in annotated lesions.

For every annotated test slide of a fold, every budget k and every selection strategy
(``ixtli_experiments.evaluate.strategies``), k tiles are chosen with :func:`~ixtli_experiments.evaluate.strategies.choose`
and compared with the slide's lesion annotation. A stochastic strategy is drawn ``--draws``
times per slide and budget; a deterministic one once. Each annotated slide is scored in the
fold where it is a test slide, by models that did not see it in training.

Annotations
-----------
One ASAP XML file per slide, ``<annotations>/{slide_id}.xml``, as released with CAMELYON16
and CAMELYON17: ``Annotation`` elements with ``Coordinate`` vertices ``X``, ``Y`` at level 0
and a ``PartOfGroup`` attribute. Polygons of the groups ``Tumor``, ``metastases``, ``_0``
and ``_1`` are lesions; polygons of ``Exclusion`` and ``_2`` are normal tissue cut out of
them. The lesion area is the union of the lesion polygons minus the union of the exclusion
polygons, the rule of the challenges' masks (ASAP's annotation-to-mask conversion draws the
exclusion label last).

Tile labels
-----------
A tile is the square of side ``patch_size_level0`` (an attribute of the tile coordinates;
512 px at level 0 for 256 px tiles at 20x from a 40x scan) whose top-left corner is its
coordinate. Two rules label a tile as lesion:

``overlap`` (default)
    The lesion covers more than ``--area-fraction`` of the tile's area (default 0: any
    overlap). The area is measured on a raster of the lesion with 32 cells along a tile
    side (16 level-0 px for 512 px tiles), which counts the cells crossed by a polygon's
    boundary as inside.
``centre``
    The tile's centre lies in a lesion polygon and in no exclusion polygon, tested on the
    polygons themselves.

Isolated tumour cells and small micro-metastases are often smaller than a tile and cover no
tile centre: on CAMELYON17, 7 of the 16 annotated slides with isolated tumour cells have no
tile whose centre is in a lesion, and every annotated slide has a tile that overlaps one.

Measures
--------
Per slide, strategy and budget, averaged over the draws:

``precision``
    Fraction of the chosen tiles in a lesion.
``hit``
    Share of draws with at least one chosen tile in a lesion.

and per slide ``chance``, the fraction of the slide's tiles in a lesion (the expected
precision of a uniform draw), and ``lesion_area``, the lesion's share of the tiled area.
A budget at or above the slide's number of tiles keeps every tile.

Scores
------
The selector strategies use the U-Nets of ``--selector`` (an ixtli run) on the thumbnail,
drawn with that run's sampling temperature; the haematoxylin strategies use the same
thumbnail and grid. The attention strategies use the attention logits over every tile of
``--attention``, a run with an attention classifier (by default the head of the
``--selector`` run). Scores are obtained as in ``ixtli_experiments.evaluate.degradation``.

Outputs
-------
Under the output directory (by default ``<selector run>/localisation``), with the settings in
``localisation.yaml``:

``fold_{k}_slides.csv``
    One row per annotated test slide, strategy and budget.
``summary.csv``
    Mean over slides of every measure, by lesion stage (the ``stage`` column of the label
    table, when present) and over all slides, for each strategy and budget.

A fold whose slide table exists is not scored again; the summary is always recomputed from
the slide tables.

Notes
-----
Each slide, fold and strategy has its own random stream, seeded with
``(seed, fold, strategy, crc32(slide_id))``, so the draws of a slide do not depend on the
other slides, strategies or folds evaluated.

Usage::

    python -m ixtli_experiments.evaluate.localisation --cohort cohorts/camelyon17/cohort.yaml \\
        --selector ixtli_seed32 --attention abmil_nodropout \\
        --annotations /data/CAMELYON17/annotations --folds 0-9
"""
import argparse
import os
import xml.etree.ElementTree as ET
import zlib

import h5py
import numpy as np
import pandas as pd
import torch
from matplotlib.path import Path
from PIL import Image, ImageDraw
from tqdm import tqdm

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import (FeatureStore, ThumbnailCache, read_coords, thumbnail_tensor,
                               tile_cells)
from ixtli_experiments.evaluate.degradation import Models, resolve_run
from ixtli_experiments.evaluate.strategies import STRATEGIES, choose, hematoxylin_map, is_stochastic
from ixtli.train.ixtli import parse_folds

BUDGETS = (4, 16, 64, 256)
LESION_GROUPS = frozenset({'Tumor', 'tumor', 'metastases', '_0', '_1'})
EXCLUSION_GROUPS = frozenset({'Exclusion', 'exclusion', '_2'})
STAGE_ORDER = ('negative', 'itc', 'micro', 'macro')
CELLS_PER_TILE = 32


def read_annotation(path):
    """Lesion and exclusion polygons of an ASAP annotation file.

    Parameters
    ----------
    path : str

    Returns
    -------
    lesions, exclusions : list of ndarray, shape (V, 2)
        Level-0 ``(x, y)`` vertices of each polygon, in the order of their ``Order``
        attribute. Annotations with fewer than three vertices are left out.

    Raises
    ------
    ValueError
        If an annotation belongs to a group that is neither a lesion nor an exclusion group.
    """
    lesions, exclusions = [], []
    for ann in ET.parse(path).getroot().iter('Annotation'):
        group = ann.get('PartOfGroup')
        if group in LESION_GROUPS:
            target = lesions
        elif group in EXCLUSION_GROUPS:
            target = exclusions
        else:
            raise ValueError(f'{path}: annotation {ann.get("Name")!r} in unknown group {group!r}')
        vertices = sorted((int(c.get('Order', i)), float(c.get('X')), float(c.get('Y')))
                          for i, c in enumerate(ann.iter('Coordinate')))
        if len(vertices) >= 3:
            target.append(np.array([(x, y) for _, x, y in vertices], dtype=np.float64))
    return lesions, exclusions


def in_polygons(points, polygons):
    """Whether each point lies in at least one polygon.

    Parameters
    ----------
    points : ndarray, shape (N, 2)
    polygons : list of ndarray, shape (V, 2)

    Returns
    -------
    ndarray of bool, shape (N,)
    """
    points = np.asarray(points, dtype=np.float64)
    out = np.zeros(len(points), dtype=bool)
    for poly in polygons:
        near = (points >= poly.min(0)).all(1) & (points <= poly.max(0)).all(1) & ~out
        idx = np.flatnonzero(near)
        if len(idx):
            out[idx] = Path(poly).contains_points(points[idx])
    return out


def lesion_raster(lesions, exclusions, cell):
    """Lesion area rasterised over the bounding box of the lesion polygons.

    Cell ``(i, j)`` covers the level-0 square ``[x0 + j * cell, x0 + (j + 1) * cell)`` by
    ``[y0 + i * cell, y0 + (i + 1) * cell)``. The lesion polygons are filled with 1 and the
    exclusion polygons with 0 after them. A cell is filled when its centre lies in the
    polygon or the polygon's boundary crosses it, so a lesion's raster extends at most one
    cell beyond its boundary.

    Parameters
    ----------
    lesions, exclusions : list of ndarray, shape (V, 2)
        Level-0 polygons, as returned by :func:`read_annotation`.
    cell : float
        Side of a raster cell in level-0 pixels.

    Returns
    -------
    mask : ndarray of bool, shape (H, W)
    origin : ndarray, shape (2,)
        Level-0 ``(x0, y0)`` of the top-left corner of the raster.
    """
    if not lesions:
        return np.zeros((0, 0), dtype=bool), np.zeros(2)
    pts = np.concatenate(lesions)
    origin = np.floor(pts.min(0) / cell) * cell
    w, h = np.ceil((pts.max(0) - origin) / cell).astype(int) + 1
    img = Image.new('L', (int(w), int(h)), 0)
    draw = ImageDraw.Draw(img)
    # PIL places pixel centres on integer coordinates; cell centres are at half cells.
    for polygons, value in ((lesions, 1), (exclusions, 0)):
        for poly in polygons:
            xy = (poly - origin) / cell - 0.5
            draw.polygon([tuple(p) for p in xy], fill=value)
    return np.asarray(img, dtype=bool), origin


def tile_lesion_fraction(coords, side, lesions, exclusions, cells_per_tile=CELLS_PER_TILE):
    """Share of each tile's area in the lesion, and whether its centre is in the lesion.

    The centre is tested on the polygons; the share is measured on :func:`lesion_raster`
    with ``cells_per_tile`` cells along a tile side.

    Parameters
    ----------
    coords : ndarray, shape (N, 2)
        Level-0 ``(x, y)`` of the tiles' top-left corners.
    side : float
        Tile side in level-0 pixels.
    lesions, exclusions : list of ndarray, shape (V, 2)
        Level-0 polygons, as returned by :func:`read_annotation`.
    cells_per_tile : int

    Returns
    -------
    fraction : ndarray of float, shape (N,)
    centre : ndarray of bool, shape (N,)
    """
    xy = np.asarray(coords, dtype=np.float64).reshape(-1, 2)
    mid = xy + side / 2.0
    centre = in_polygons(mid, lesions) & ~in_polygons(mid, exclusions)
    fraction = np.zeros(len(xy))
    cell = float(side) / cells_per_tile
    mask, origin = lesion_raster(lesions, exclusions, cell)
    if not mask.any():
        return fraction, centre
    h, w = mask.shape
    integral = np.zeros((h + 1, w + 1), dtype=np.int32)
    integral[1:, 1:] = mask.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    lo = np.rint((xy - origin) / cell).astype(np.int64)
    c0, c1 = np.clip(lo[:, 0], 0, w), np.clip(lo[:, 0] + cells_per_tile, 0, w)
    r0, r1 = np.clip(lo[:, 1], 0, h), np.clip(lo[:, 1] + cells_per_tile, 0, h)
    inside = (integral[r1, c1].astype(np.int64) - integral[r0, c1] - integral[r1, c0]
              + integral[r0, c0])
    return inside / float(cells_per_tile ** 2), centre


def tile_side(cohort, slide_id):
    """Level-0 side of a slide's tiles: the ``patch_size_level0`` attribute of its coordinates.

    Without it, the ``patch_size`` attribute scaled by ``level0_magnification /
    target_magnification``, or ``patch_size`` alone.
    """
    with h5py.File(cohort.coords_path(slide_id), 'r') as f:
        attrs = f['coords'].attrs
        if 'patch_size_level0' in attrs:
            return float(attrs['patch_size_level0'])
        if 'patch_size' not in attrs:
            raise ValueError(f'{slide_id}: no tile size with the coordinates')
        scale = 1.0
        if 'level0_magnification' in attrs and 'target_magnification' in attrs:
            scale = float(attrs['level0_magnification']) / float(attrs['target_magnification'])
        return float(attrs['patch_size']) * scale


def label_tiles(coords, side, annotation, rule='overlap', area_fraction=0.0):
    """Tiles in a lesion, and the lesion's share of the tiled area.

    Parameters
    ----------
    coords : ndarray, shape (N, 2)
    side : float
        Tile side in level-0 pixels.
    annotation : str
        ASAP XML file of the slide.
    rule : {'overlap', 'centre'}
        ``overlap``: the lesion covers more than ``area_fraction`` of the tile; ``centre``:
        the tile's centre is in the lesion.
    area_fraction : float

    Returns
    -------
    inside : ndarray of bool, shape (N,)
    lesion_area : float
        Mean lesion fraction of the tiles.
    """
    lesions, exclusions = read_annotation(annotation)
    fraction, centre = tile_lesion_fraction(coords, side, lesions, exclusions)
    if rule not in ('overlap', 'centre'):
        raise ValueError(f'unknown rule {rule!r}; expected overlap or centre')
    inside = centre if rule == 'centre' else fraction > area_fraction
    return inside, float(fraction.mean()) if len(fraction) else 0.0


def score_draws(inside, subsets):
    """Precision and hit of each chosen subset.

    Parameters
    ----------
    inside : ndarray of bool, shape (N,)
    subsets : list of ndarray of int

    Returns
    -------
    precision, hit : ndarray of float, shape (len(subsets),)
    """
    hits = [inside[np.asarray(s)] for s in subsets]
    return (np.array([h.mean() for h in hits], dtype=np.float64),
            np.array([h.any() for h in hits], dtype=np.float64))


def slide_rng(seed, fold, strategy, slide_id):
    """Random stream of one slide, fold and strategy."""
    return np.random.default_rng([seed, fold, list(STRATEGIES).index(strategy),
                                  zlib.crc32(slide_id.encode())])


def build_parser():
    p = argparse.ArgumentParser(prog='ixtli-localisation', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--selector', required=True, help='ixtli run whose selector chooses tiles')
    p.add_argument('--attention', default=None,
                   help='run whose attention over every tile scores the attention strategies; '
                        'defaults to the head of --selector')
    p.add_argument('--annotations', required=True, help='directory of {slide_id}.xml files')
    p.add_argument('--rule', default='overlap', choices=['overlap', 'centre'],
                   help='a tile is lesion when the lesion covers more than --area-fraction of '
                        'it (overlap) or when its centre is in the lesion (centre)')
    p.add_argument('--area-fraction', type=float, default=0.0,
                   help='share of a tile the lesion must exceed under the overlap rule')
    p.add_argument('--out', default=None, help='output directory')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--folds', default='0-9', help='fold indices, e.g. 0,1 or 0-9')
    p.add_argument('--partition', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--strategies', default=','.join(STRATEGIES), help='comma-separated')
    p.add_argument('--budgets', default=','.join(map(str, BUDGETS)), help='tiles per slide')
    p.add_argument('--draws', type=int, default=30, help='draws of each stochastic strategy')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default=None)
    return p


def build_models(args, cohort, root, device):
    """Attention classifier and selector, loaded as ``ixtli_experiments.evaluate.degradation`` does."""
    ns = argparse.Namespace(classifier=args.attention or args.selector, selector=args.selector,
                            classifier_weights=None, classifier_model='clam_sb',
                            selector_weights=None, selector_arch='resnet34',
                            thumbnail_size=1024, grid_size=336)
    return Models(ns, cohort, root, device)


def read_stages(cohort):
    """Lesion stage of every slide from the ``stage`` column of the label table, if any."""
    df = pd.read_csv(cohort.labels, dtype={'slide_id': str})
    if 'stage' not in df.columns:
        return {}
    return dict(zip(df['slide_id'], df['stage'].astype(str)))


def localise_fold(args, cohort, models, fold, strategies, budgets, labels, stages):
    """One row per annotated slide of a fold, strategy and budget."""
    slides = [s for s in fold_slides(cohort, fold, [args.partition], labels)
              if os.path.exists(os.path.join(args.annotations, f'{s.slide_id}.xml'))]
    if not slides:
        return pd.DataFrame()
    model = models.classifier(fold)
    if not model.has_attention:
        strategies = [s for s in strategies if STRATEGIES[s][0] != 'attention']
    sources = {STRATEGIES[s][0] for s in strategies}
    unet = models.selector(fold) if 'selector' in sources else None
    store = FeatureStore(cohort)
    thumbs = ThumbnailCache(cohort, config.cache_dir(args.output_root, cohort),
                            models.thumbnail_size)
    rows = []
    for slide in tqdm(slides, desc=f'fold {fold}'):
        coords, _ = read_coords(cohort, slide.slide_id)
        with h5py.File(slide.features, 'r') as f:
            n = int(f[cohort.feature_key].shape[0])
        if n == 0 or len(coords) != n:
            print(f'  {slide.slide_id}: {n} features and {len(coords)} coordinates, skipped')
            continue
        side = tile_side(cohort, slide.slide_id)
        inside, lesion_area = label_tiles(coords, side,
                                          os.path.join(args.annotations, f'{slide.slide_id}.xml'),
                                          args.rule, args.area_fraction)
        scores = {}
        if 'attention' in sources:
            x = store.tensor(slide.features, models.device)
            with torch.no_grad():
                a, _ = model.attend(x)
            scores['attention'] = a.cpu().numpy().astype(np.float64)
        if sources & {'selector', 'hema'}:
            thumb, level0 = thumbs.get(slide.slide_id)
            gx, gy = tile_cells(coords, level0, models.grid_size)
            if unet is not None:
                with torch.no_grad():
                    smap = unet(thumbnail_tensor(thumb, models.device))[0, 0].cpu().numpy()
                scores['selector'] = smap[gy, gx].astype(np.float64)
            if 'hema' in sources:
                scores['hema'] = hematoxylin_map(thumb, models.grid_size)[gy, gx]
        base = {'fold': fold, 'slide_id': slide.slide_id,
                'stage': stages.get(slide.slide_id, 'unstaged'), 'tiles': n,
                'lesion_tiles': int(inside.sum()), 'chance': float(inside.mean()),
                'lesion_area': lesion_area}
        for s in strategies:
            rng = slide_rng(args.seed, fold, s, slide.slide_id)
            src = STRATEGIES[s][0]
            for b in budgets:
                k = min(b, n)
                t = args.draws if is_stochastic(s) and k < n else 1
                subsets = [choose(s, k, n, rng, scores.get(src), coords, models.temperature)
                           for _ in range(t)]
                precision, hit = score_draws(inside, subsets)
                rows.append({**base, 'strategy': s, 'k': b, 'draws': t,
                             'precision': precision.mean(), 'hit': hit.mean()})
    return pd.DataFrame(rows)


def summarise(slides):
    """Mean of every measure over slides, by stage and over all slides."""
    measures = ['precision', 'hit', 'chance', 'lesion_area']
    by_stage = slides.groupby(['stage', 'strategy', 'k'])[measures].mean()
    by_stage['slides'] = slides.groupby(['stage', 'strategy', 'k']).size()
    overall = slides.groupby(['strategy', 'k'])[measures].mean()
    overall['slides'] = slides.groupby(['strategy', 'k']).size()
    overall = pd.concat({'all': overall}, names=['stage'])
    out = pd.concat([by_stage, overall]).reset_index()
    stage_rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    out['_stage'] = out['stage'].map(lambda s: stage_rank.get(s, len(STAGE_ORDER) + (s == 'all')))
    out['_strategy'] = out['strategy'].map(list(STRATEGIES).index)
    return (out.sort_values(['_stage', '_strategy', 'k']).drop(columns=['_stage', '_strategy'])
            .reset_index(drop=True))


def format_table(summary):
    """Precision and hit of each strategy (rows) by budget (columns), one block per stage."""
    order = [s for s in STRATEGIES if s in set(summary['strategy'])]
    blocks = []
    for stage, df in summary.groupby('stage', sort=False):
        table = pd.concat({m: df.pivot(index='strategy', columns='k', values=m).reindex(order)
                           for m in ('precision', 'hit')}, axis=1)
        table.columns = [f'{"p" if m == "precision" else "hit"}@{k}' for m, k in table.columns]
        blocks.append(f'{stage}: {int(df.slides.max())} slides, chance precision '
                      f'{df.chance.mean():.4f}, lesion area {df.lesion_area.mean():.4f}\n'
                      + table.to_string(float_format=lambda v: f'{v:.3f}'))
    return '\n\n'.join(blocks)


def main(argv=None):
    args = build_parser().parse_args(argv)
    cohort = config.load_cohort(args.cohort)
    args.output_root = config.output_root(args.output_root)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    models = build_models(args, cohort, args.output_root, device)

    strategies = [s.strip() for s in args.strategies.split(',') if s.strip()]
    unknown = set(strategies) - set(STRATEGIES)
    if unknown:
        raise SystemExit(f'unknown strategies {sorted(unknown)}; choose from {list(STRATEGIES)}')
    budgets = [int(b) for b in args.budgets.split(',')]
    if min(budgets) < 1:
        raise SystemExit('budgets must be positive')

    out = args.out or os.path.join(resolve_run(args.output_root, cohort, args.selector),
                                   'localisation')
    os.makedirs(out, exist_ok=True)
    settings = {'cohort': cohort.name, 'partition': args.partition, 'strategies': strategies,
                'budgets': budgets, 'draws': args.draws, 'seed': args.seed,
                'annotations': os.path.abspath(args.annotations),
                'rule': args.rule, 'area_fraction': args.area_fraction,
                'cells_per_tile': CELLS_PER_TILE,
                'attention': models.classifier_weights, 'selector': models.selector_weights,
                'sample_temperature': models.temperature,
                'thumbnail_size': models.thumbnail_size, 'grid_size': models.grid_size}
    config.record_settings(os.path.join(out, 'localisation.yaml'), settings)
    print(f'localisation on {cohort.name}, strategies {strategies} -> {out}', flush=True)

    labels, stages = read_labels(cohort), read_stages(cohort)
    tables = []
    for fold in parse_folds(args.folds):
        path = os.path.join(out, f'fold_{fold}_slides.csv')
        if not os.path.exists(path):
            df = localise_fold(args, cohort, models, fold, strategies, budgets, labels, stages)
            if df.empty:
                print(f'fold {fold}: no annotated {args.partition} slide')
                continue
            df.to_csv(path, index=False)
        tables.append(pd.read_csv(path, dtype={'slide_id': str, 'stage': str}))
    if not tables:
        raise SystemExit(f'no annotated {args.partition} slide in folds {args.folds}')
    summary = summarise(pd.concat(tables, ignore_index=True))
    summary.to_csv(os.path.join(out, 'summary.csv'), index=False)
    print(format_table(summary), flush=True)


if __name__ == '__main__':
    main()
