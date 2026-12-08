"""Overlap of a score over the tiles with the annotated lesions: Dice and AUPRC.

For every annotated test slide of a fold with lesion tiles, three scores over its tiles are
compared with the tiles that lie in a lesion (``ixtli_experiments.evaluate.localisation``, the overlap rule):
the scores of the U-Net of ``--selector`` on the thumbnail, the attention logits of the full-bag
classifier ``--attention`` over every tile, and the haematoxylin density of the thumbnail. Each
annotated slide is scored in the fold where it is a test slide.

Measures, per slide and score
-----------------------------
``dice_at_lesion_size``
    The ``m`` tiles of highest score, ``m`` the number of lesion tiles of the slide, against the
    lesion tiles: with as many tiles chosen as there are in the lesion, Dice equals precision and
    recall, and no threshold is chosen. Tiles tied at the cut share the remaining places, and the
    lesion tiles among them count in proportion (the expectation over the orders of the ties).
``max_dice``
    The largest Dice over every threshold at a distinct score.
``auprc``
    Average precision of the score for the lesion tiles (``sklearn``), threshold-free.

and per slide the chance level of the first and the third, the fraction of the slide's tiles in
a lesion (a uniform ranking has that expected Dice at the lesion size and that AUPRC).

Outputs
-------
Under the output directory (by default ``<selector run>/lesion_overlap``): ``fold_{k}_slides.csv``
(one row per slide and score) and ``summary.csv`` (the mean over slides, by lesion stage and over
every slide), with the settings in ``lesion_overlap.yaml``. A fold whose table exists is skipped.

Usage::

    python -m ixtli_experiments.evaluate.lesion_overlap --cohort cohorts/camelyon17/cohort.yaml \\
        --selector ixtli_temp05_seed32 --attention abmil_nodropout \\
        --annotations /data/CAMELYON17/annotations --folds 0-9
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from tqdm import tqdm

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import FeatureStore, ThumbnailCache, read_coords, thumbnail_tensor, tile_cells
from ixtli_experiments.evaluate.degradation import resolve_run
from ixtli_experiments.evaluate.localisation import STAGE_ORDER, build_models, label_tiles, read_stages, tile_side
from ixtli_experiments.evaluate.strategies import hematoxylin_map
from ixtli.train.ixtli import parse_folds

SOURCES = ('selector', 'attention', 'hema')
MEASURES = ('dice_at_lesion_size', 'max_dice', 'auprc')


def dice_at_size(scores, inside):
    """Expected Dice of the ``m = inside.sum()`` tiles of highest score against ``inside``, ties
    at the cut broken uniformly at random."""
    m = int(inside.sum())
    if m == 0:
        return float('nan')
    order = np.argsort(-scores, kind='stable')
    cut = scores[order[m - 1]]
    above = scores > cut
    tied = scores == cut
    left = m - int(above.sum())
    tp = inside[above].sum() + left * inside[tied].mean()
    return float(2 * tp / (2 * m))


def max_dice(scores, inside):
    """Largest Dice over the thresholds at the distinct scores (every tile at a score taken)."""
    m = int(inside.sum())
    if m == 0:
        return float('nan')
    order = np.argsort(-scores, kind='stable')
    s, t = scores[order], inside[order].astype(np.float64)
    last = np.flatnonzero(np.r_[s[1:] != s[:-1], True])          # last index of each distinct score
    tp = np.cumsum(t)[last]
    chosen = last + 1
    return float((2 * tp / (chosen + m)).max())


def overlap_fold(args, cohort, models, fold, labels, stages):
    """One row per annotated test slide with lesion tiles and score."""
    slides = [s for s in fold_slides(cohort, fold, ['test'], labels)
              if os.path.exists(os.path.join(args.annotations, f'{s.slide_id}.xml'))]
    if not slides:
        return pd.DataFrame()
    model, unet = models.classifier(fold), models.selector(fold)
    store = FeatureStore(cohort)
    thumbs = ThumbnailCache(cohort, config.cache_dir(args.output_root, cohort), models.thumbnail_size)
    rows = []
    for slide in tqdm(slides, desc=f'fold {fold}'):
        coords, _ = read_coords(cohort, slide.slide_id)
        with h5py.File(slide.features, 'r') as f:
            n = int(f[cohort.feature_key].shape[0])
        if n == 0 or len(coords) != n:
            print(f'  {slide.slide_id}: {n} features and {len(coords)} coordinates, skipped')
            continue
        inside, _ = label_tiles(coords, tile_side(cohort, slide.slide_id),
                                os.path.join(args.annotations, f'{slide.slide_id}.xml'), 'overlap', 0.0)
        if not inside.any():
            continue
        thumb, level0 = thumbs.get(slide.slide_id)
        gx, gy = tile_cells(coords, level0, models.grid_size)
        with torch.no_grad():
            smap = unet(thumbnail_tensor(thumb, models.device))[0, 0].cpu().numpy()
            a, _ = model.attend(store.tensor(slide.features, models.device))
        scores = {'selector': smap[gy, gx].astype(np.float64),
                  'attention': a.cpu().numpy().astype(np.float64),
                  'hema': hematoxylin_map(thumb, models.grid_size)[gy, gx].astype(np.float64)}
        base = {'fold': fold, 'slide_id': slide.slide_id, 'stage': stages.get(slide.slide_id, 'unstaged'),
                'tiles': n, 'lesion_tiles': int(inside.sum()), 'chance': float(inside.mean())}
        for source, sc in scores.items():
            rows.append({**base, 'source': source, 'dice_at_lesion_size': dice_at_size(sc, inside),
                         'max_dice': max_dice(sc, inside), 'auprc': float(average_precision_score(inside, sc))})
    return pd.DataFrame(rows)


def summarise(slides):
    """Mean of every measure and of chance over slides, by stage and over every slide."""
    cols = list(MEASURES) + ['chance']
    by_stage = slides.groupby(['stage', 'source'])[cols].mean()
    by_stage['slides'] = slides.groupby(['stage', 'source']).size()
    overall = slides.groupby('source')[cols].mean()
    overall['slides'] = slides.groupby('source').size()
    overall = pd.concat({'all': overall}, names=['stage'])
    out = pd.concat([by_stage, overall]).reset_index()
    rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    out['_stage'] = out['stage'].map(lambda s: rank.get(s, len(STAGE_ORDER) + (s == 'all')))
    out['_source'] = out['source'].map(list(SOURCES).index)
    return out.sort_values(['_stage', '_source']).drop(columns=['_stage', '_source']).reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m ixtli_experiments.evaluate.lesion_overlap', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--selector', required=True, help='ixtli run whose U-Net scores the tiles')
    p.add_argument('--attention', required=True, help='full-bag run whose attention scores the tiles')
    p.add_argument('--annotations', required=True, help='directory of {slide_id}.xml files')
    p.add_argument('--folds', default='0-9')
    p.add_argument('--out', default=None, help='output directory')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--device', default=None)
    args = p.parse_args(argv)
    cohort = config.load_cohort(args.cohort)
    args.output_root = config.output_root(args.output_root)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    margs = argparse.Namespace(attention=args.attention, selector=args.selector)
    models = build_models(margs, cohort, args.output_root, device)
    out = args.out or os.path.join(resolve_run(args.output_root, cohort, args.selector), 'lesion_overlap')
    os.makedirs(out, exist_ok=True)
    config.record_settings(os.path.join(out, 'lesion_overlap.yaml'),
                           {'cohort': cohort.name, 'annotations': os.path.abspath(args.annotations),
                            'rule': 'overlap', 'area_fraction': 0.0, 'selector': models.selector_weights,
                            'attention': models.classifier_weights, 'thumbnail_size': models.thumbnail_size,
                            'grid_size': models.grid_size})
    labels, stages = read_labels(cohort), read_stages(cohort)
    tables = []
    for fold in parse_folds(args.folds):
        path = os.path.join(out, f'fold_{fold}_slides.csv')
        if not os.path.exists(path):
            df = overlap_fold(args, cohort, models, fold, labels, stages)
            if df.empty:
                continue
            df.to_csv(path, index=False)
        tables.append(pd.read_csv(path, dtype={'slide_id': str, 'stage': str}))
    summary = summarise(pd.concat(tables, ignore_index=True))
    summary.to_csv(os.path.join(out, 'summary.csv'), index=False)
    with pd.option_context('display.width', 200):
        print(summary.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
