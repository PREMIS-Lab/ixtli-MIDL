"""Degradation curves: test performance as the number of tiles per slide falls.

For every test slide of a fold, every budget k and every selection strategy
(``ixtli_experiments.evaluate.strategies``), k tiles are chosen and classified. Budget 0 keeps every
tile. A stochastic strategy is drawn ``--draws`` times per slide and budget; a
deterministic one once.

Classifier and selector
-----------------------
``--classifier`` is a run directory (a name under ``<output root>/<cohort>/`` or a path):
an ixtli run (``ixtli.train.ixtli``, weights ``checkpoints/head_fold_{k}.pt``), a CLAM-SB or
CLAM-MB run (``ixtli_experiments.train.clam``, ``checkpoints/clam_fold_{k}.pt``) or another full-bag
baseline (``ixtli_experiments.train.mil``, ``checkpoints/model_fold_{k}.pt``). ``--selector`` is an
ixtli run whose U-Nets choose the tiles of the selector strategies; it defaults to the
classifier when that is an ixtli run, so evaluating an ixtli run needs only
``--classifier``. Pairing a baseline classifier with an ixtli selector evaluates the
selector alone. Checkpoints trained elsewhere are given as path patterns with ``{fold}``
(``--classifier-weights``, ``--selector-weights``).

The classifier pools the chosen tiles with its attention, softmax-normalised over them; a
classifier trained with ``--pool selector`` pools with the selector's scores instead. A model
without one attention logit per tile (TransMIL, DTFD-MIL) is not evaluated with the attention
strategies.

Outputs
-------
Under the output directory (by default ``<classifier run>/evaluation``, or
``evaluation_selector-<name>`` for another selector):

``predictions/fold_{k}_{strategy}.npz``
    ``probs`` [budgets, slides, draws, classes], ``labels``, ``slide_ids``, ``budgets``.
``fold_{k}_metrics.csv``
    One row per strategy and budget: AUROC, AUPRC, accuracy, balanced accuracy and macro
    F1, each averaged over the draws, and the standard deviation of AUROC over the draws.

A strategy whose predictions exist is not evaluated again; the metrics are always
recomputed from the predictions. Every strategy is evaluated on the same slides, those with
features, matching coordinates and a thumbnail, so strategies and methods can be compared
slide by slide.

Notes
-----
Each fold and strategy has its own random stream, seeded with ``(seed, fold, strategy)``,
so adding a strategy does not change the draws of the others.

Usage::

    ixtli-evaluate --cohort cohorts/tcga_brca_er/cohort.yaml --classifier ixtli_seed32 \\
        --folds 0-9 --output-root /path/to/outputs
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import (FeatureStore, ThumbnailCache, read_coords, thumbnail_tensor,
                               tile_cells)
from ixtli.inference import read_run, resolve_run  # noqa: F401  (imported from here by the competitors)
from ixtli_experiments.evaluate.strategies import STRATEGIES, choose, hematoxylin_map, is_stochastic
from ixtli.metrics import summary
from ixtli.models.heads import CLAMMB, FULL_BAG, build_ixtli_head
from ixtli.models.mil import CLAMSB, load_state
from ixtli.models.unet import build_unet
from ixtli.train.ixtli import parse_folds

BUDGETS = (0, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4)


def build_parser():
    p = argparse.ArgumentParser(prog='ixtli-evaluate', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--classifier', default=None, help='run whose classifier is evaluated')
    p.add_argument('--selector', default=None, help='ixtli run whose selector chooses tiles')
    p.add_argument('--classifier-weights', default=None,
                   help='checkpoint pattern with {fold}, instead of --classifier')
    p.add_argument('--classifier-model', default='clam_sb', choices=['ixtli', 'clam_sb'],
                   help='architecture of --classifier-weights')
    p.add_argument('--selector-weights', default=None,
                   help='U-Net checkpoint pattern with {fold}, instead of --selector')
    p.add_argument('--selector-arch', default='resnet34', help='architecture of --selector-weights')
    p.add_argument('--thumbnail-size', type=int, default=1024,
                   help='thumbnail side for --selector-weights and the stain strategies')
    p.add_argument('--grid-size', type=int, default=336, help='selector output side')
    p.add_argument('--out', default=None, help='output directory')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--folds', default='0-9', help='fold indices, e.g. 0,1 or 0-9')
    p.add_argument('--partition', default='test', choices=['train', 'val', 'test'])
    p.add_argument('--strategies', default=','.join(STRATEGIES),
                   help='comma-separated; the selector strategies are skipped without a selector')
    p.add_argument('--budgets', default=','.join(map(str, BUDGETS)),
                   help='tiles per slide; 0 keeps every tile')
    p.add_argument('--draws', type=int, default=30, help='draws of each stochastic strategy')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', default=None)
    return p


class Models:
    """Classifier and selector of each fold, as named on the command line."""

    def __init__(self, args, cohort, root, device):
        self.device, self.cohort = device, cohort
        self.pool, self.temperature = 'attention', 1.0
        self.thumbnail_size, self.grid_size = args.thumbnail_size, args.grid_size
        self.unet_arch = args.selector_arch
        if args.classifier:
            path = resolve_run(root, cohort, args.classifier)
            run = read_run(path)
            self.kind, self.run = run['model'], run
            name = {'ixtli': 'head', 'clam_sb': 'clam', 'clam_mb': 'clam'}.get(self.kind, 'model')
            self.classifier_weights = os.path.join(path, 'checkpoints', f'{name}_fold_{{fold}}.pt')
            self.dropout = run.get('dropout', 0.25)
            if self.kind == 'ixtli':
                self.pool = run['pool']
            if (args.selector is None and args.selector_weights is None and self.kind == 'ixtli'
                    and run.get('selector', 'unet') != 'none'):
                args.selector = path
        elif args.classifier_weights:
            self.kind, self.classifier_weights, self.dropout = args.classifier_model, args.classifier_weights, 0.25
            self.run = {}
        else:
            raise SystemExit('give --classifier or --classifier-weights')

        self.selector_weights = args.selector_weights
        if args.selector:
            path = resolve_run(root, cohort, args.selector)
            run = read_run(path)
            if run['model'] != 'ixtli':
                raise SystemExit(f'{path} is not an ixtli run')
            self.selector_weights = os.path.join(path, 'checkpoints', 'unet_fold_{fold}.pt')
            self.unet_arch = run['unet_arch']
            self.thumbnail_size, self.grid_size = run['thumbnail_size'], run['grid_size']
            self.temperature = run.get('sample_temperature', 1.0)
        if self.pool == 'selector' and not self.selector_weights:
            raise SystemExit('a classifier that pools with the selector needs a selector')

    def classifier(self, fold):
        n, d = self.cohort.n_classes, self.cohort.feature_dim
        if self.kind == 'ixtli':
            model = build_ixtli_head(d, n, self.run)
        elif self.kind in ('clam_sb', 'clam_mb'):
            model = (CLAMSB if self.kind == 'clam_sb' else CLAMMB)(d, n, dropout=self.dropout)
        elif self.kind in FULL_BAG:
            model = FULL_BAG[self.kind](d, n)
        else:
            raise SystemExit(f'unknown model {self.kind!r}')
        return load_state(model, self.classifier_weights.format(fold=fold)).to(self.device).eval()

    def selector(self, fold):
        if not self.selector_weights:
            return None
        grid = self.grid_size if self.grid_size != self.thumbnail_size else None
        unet = build_unet(self.unet_arch, out_size=grid, pretrained=False)
        state = torch.load(self.selector_weights.format(fold=fold), map_location='cpu',
                           weights_only=True)
        unet.load_state_dict(state)
        return unet.to(self.device).eval()


def evaluate_fold(args, cohort, models, fold, strategies, budgets, out, labels):
    """Predictions of every missing strategy of one fold."""
    pred_dir = os.path.join(out, 'predictions')
    todo = [s for s in strategies
            if not os.path.exists(os.path.join(pred_dir, f'fold_{fold}_{s}.npz'))]
    if not todo:
        return
    model = models.classifier(fold)
    if not model.has_attention:
        todo = [s for s in todo if STRATEGIES[s][0] != 'attention']
        if not todo:
            return
    need_selector = models.pool == 'selector' or any(STRATEGIES[s][0] == 'selector' for s in todo)
    unet = models.selector(fold) if need_selector else None
    slides = fold_slides(cohort, fold, [args.partition], labels)
    store = FeatureStore(cohort)
    thumbs = ThumbnailCache(cohort, config.cache_dir(args.output_root, cohort),
                            models.thumbnail_size)
    thumbs.fill([s.slide_id for s in slides])
    rngs = {s: np.random.default_rng([args.seed, fold, list(STRATEGIES).index(s)]) for s in todo}
    draws = {s: args.draws if is_stochastic(s) else 1 for s in todo}
    probs = {s: [] for s in todo}
    kept = []
    for slide in tqdm(slides, desc=f'fold {fold}'):
        with h5py.File(slide.features, 'r') as f:
            n = int(f[cohort.feature_key].shape[0])
        coords, _ = read_coords(cohort, slide.slide_id)
        if n == 0 or len(coords) != n:
            print(f'  {slide.slide_id}: {n} features and {len(coords)} coordinates, skipped')
            continue
        x = store.tensor(slide.features, models.device)
        with torch.no_grad():
            a, state = model.attend(x)
        scores = {} if a is None else {'attention': a.cpu().numpy().astype(np.float64)}
        try:
            thumb, level0 = thumbs.get(slide.slide_id)
        except Exception as e:
            print(f'  {slide.slide_id}: no thumbnail ({e}), skipped')
            continue
        gx, gy = tile_cells(coords, level0, models.grid_size)
        if unet is not None:
            with torch.no_grad():
                smap = unet(thumbnail_tensor(thumb, models.device))[0, 0].cpu().numpy()
            scores['selector'] = smap[gy, gx].astype(np.float64)
        if any(STRATEGIES[s][0] == 'hema' for s in todo):
            scores['hema'] = hematoxylin_map(thumb, models.grid_size)[gy, gx]
        pool_scores = (torch.as_tensor(scores['selector'], device=models.device, dtype=x.dtype)
                       if models.pool == 'selector' else None)
        kept.append(slide)
        for s in todo:
            src = STRATEGIES[s][0]
            per_budget = []
            for b in budgets:
                k = n if b <= 0 else min(b, n)
                t = draws[s] if k < n else 1
                subsets = [choose(s, k, n, rngs[s], scores.get(src), coords, models.temperature)
                           for _ in range(t)]
                p = model.classify_subsets(a, state, subsets, pool_scores)
                per_budget.append(np.repeat(p, draws[s], axis=0) if t == 1 else p)
            probs[s].append(np.stack(per_budget))                       # [B, T, C]

    os.makedirs(pred_dir, exist_ok=True)
    for s in todo:
        np.savez_compressed(os.path.join(pred_dir, f'fold_{fold}_{s}.npz'),
                            probs=np.stack(probs[s], axis=1).astype(np.float32),
                            labels=np.array([sl.label for sl in kept]),
                            slide_ids=np.array([sl.slide_id for sl in kept]),
                            budgets=np.array(budgets))


def fold_metrics(out, fold, strategies=STRATEGIES):
    """Metrics of every strategy of one fold, from its saved predictions.

    ``strategies`` names the prediction files looked for, ``predictions/fold_{k}_{s}.npz``;
    the competitor methods pass their own names.
    """
    pred_dir = os.path.join(out, 'predictions')
    rows = []
    for s in strategies:
        path = os.path.join(pred_dir, f'fold_{fold}_{s}.npz')
        if not os.path.exists(path):
            continue
        d = np.load(path)
        for bi, b in enumerate(d['budgets']):
            per_draw = pd.DataFrame([summary(d['labels'], d['probs'][bi, :, t])
                                     for t in range(d['probs'].shape[2])])
            row = {'strategy': s, 'k': int(b), **per_draw.mean().to_dict(),
                   'auroc_std': float(per_draw['auroc'].std(ddof=0)),
                   'draws': d['probs'].shape[2], 'slides': d['probs'].shape[1]}
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, f'fold_{fold}_metrics.csv'), index=False)
    return df


def main(argv=None):
    args = build_parser().parse_args(argv)
    cohort = config.load_cohort(args.cohort)
    args.output_root = config.output_root(args.output_root)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    models = Models(args, cohort, args.output_root, device)

    strategies = [s.strip() for s in args.strategies.split(',') if s.strip()]
    unknown = set(strategies) - set(STRATEGIES)
    if unknown:
        raise SystemExit(f'unknown strategies {sorted(unknown)}; choose from {list(STRATEGIES)}')
    if not models.selector_weights:
        strategies = [s for s in strategies if STRATEGIES[s][0] != 'selector']
    budgets = [int(b) for b in args.budgets.split(',')]

    out = args.out
    if out is None:
        if not args.classifier:
            raise SystemExit('give --out with --classifier-weights')
        base = resolve_run(args.output_root, cohort, args.classifier)
        own = args.selector is None or resolve_run(args.output_root, cohort, args.selector) == base
        out = os.path.join(base, 'evaluation' if own else
                           f'evaluation_selector-{os.path.basename(os.path.normpath(args.selector))}')
    os.makedirs(out, exist_ok=True)
    settings = {'cohort': cohort.name, 'partition': args.partition, 'budgets': budgets,
                'draws': args.draws, 'seed': args.seed,
                'classifier': models.classifier_weights, 'selector': models.selector_weights,
                'pool': models.pool, 'sample_temperature': models.temperature,
                'thumbnail_size': models.thumbnail_size, 'grid_size': models.grid_size}
    config.record_settings(os.path.join(out, 'evaluation.yaml'), settings)
    print(f'evaluation of {cohort.name}, strategies {strategies} -> {out}', flush=True)

    labels = read_labels(cohort)
    for fold in parse_folds(args.folds):
        evaluate_fold(args, cohort, models, fold, strategies, budgets, out, labels)
        df = fold_metrics(out, fold)
        at = df[df.k == 64] if (df.k == 64).any() else df[df.k == 0]
        print(f'fold {fold}:', ', '.join(f'{r.strategy} {r.auroc:.3f}' for r in at.itertuples()),
              flush=True)


if __name__ == '__main__':
    main()
