"""Train a full-bag MIL baseline with the recipe of its paper: DSMIL, ACMIL, TransMIL, DTFD-MIL.

Each model (``ixtli.models.heads``) is trained on every tile of each slide, one slide per
step, with the optimiser, schedule and loss of its reference implementation:

============  ==========================================================  ======  ========
model         optimiser and schedule                                      epochs  patience
============  ==========================================================  ======  ========
``dsmil``     Adam, lr 1e-4, betas (0.5, 0.9), weight decay 1e-3; cosine      50        10
              to 5e-6
``acmil``     AdamW, lr 1e-4, weight decay 1e-5; half-cycle cosine to 0      100        20
``transmil``  Lookahead (k 6, alpha 0.5) over RAdam, lr 2e-4, weight         200        10
              decay 1e-5
``dtfd_mil``  Adam, lr 1e-4, weight decay 1e-4; lr x 0.2 at epoch 100;      200        20
              gradient norm clipped at 5 per tier
============  ==========================================================  ======  ========

The loss is the model's own (``model.loss``). As for the other models of the package, the
checkpoint kept is the epoch with the lowest validation loss, and training stops after
``patience`` epochs without improvement; DTFD-MIL, which has no early stopping in its
reference code, gets CLAM's patience.

Outputs
-------
Under ``<output root>/<cohort>/<run>/`` (the run defaults to the model's name): ``run.yaml``
with the recipe, ``checkpoints/model_fold_{k}.pt`` and ``history_fold_{k}.csv``. A fold whose
checkpoint and history both exist is skipped.

Usage::

    python -m ixtli_experiments.train.mil --model dsmil --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --folds 0-9 --seed 32 --output-root /path/to/outputs
"""
import argparse
import csv
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import FeatureStore
from ixtli.metrics import auroc
from ixtli.models.heads import FULL_BAG
from ixtli_experiments.train.clam import Bags
from ixtli.train.ixtli import parse_folds

RECIPES = {
    'dsmil': {'optimizer': 'adam', 'lr': 1e-4, 'betas': [0.5, 0.9], 'weight_decay': 1e-3,
              'schedule': 'cosine', 'min_lr': 5e-6, 'epochs': 50, 'patience': 10},
    'acmil': {'optimizer': 'adamw', 'lr': 1e-4, 'weight_decay': 1e-5, 'schedule': 'cosine',
              'min_lr': 0.0, 'epochs': 100, 'patience': 20},
    'transmil': {'optimizer': 'lookahead_radam', 'lr': 2e-4, 'weight_decay': 1e-5,
                 'schedule': 'none', 'epochs': 200, 'patience': 10},
    'dtfd_mil': {'optimizer': 'adam', 'lr': 1e-4, 'weight_decay': 1e-4, 'schedule': 'step',
                 'milestones': [100], 'gamma': 0.2, 'clip': 5.0, 'epochs': 200, 'patience': 20},
}


class Lookahead:
    """Lookahead (Zhang et al., 2019): every ``k`` steps the slow weights move ``alpha`` of
    the way to the fast weights of the inner optimiser, which then restart from them."""

    def __init__(self, inner, k=6, alpha=0.5):
        self.inner, self.k, self.alpha, self.steps = inner, k, alpha, 0
        self.param_groups = inner.param_groups
        self.slow = [[p.detach().clone() for p in g['params']] for g in self.param_groups]

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = self.inner.step(closure)
        self.steps += 1
        if self.steps % self.k == 0:
            for group, slow in zip(self.param_groups, self.slow):
                for p, q in zip(group['params'], slow):
                    q.add_(p - q, alpha=self.alpha)
                    p.copy_(q)
        return loss


def build_optimiser(model, recipe):
    """Optimisers (one per DTFD-MIL tier, else one) and the per-epoch learning-rate rule."""
    kind, lr, wd = recipe['optimizer'], recipe['lr'], recipe['weight_decay']
    if kind == 'adam' and 'betas' in recipe:
        opts = [torch.optim.Adam(model.parameters(), lr=lr, betas=tuple(recipe['betas']),
                                 weight_decay=wd)]
    elif kind == 'adam':
        groups = ([list(model.reduce.parameters()) + list(model.tier1.parameters()),
                   list(model.tier2.parameters())] if hasattr(model, 'tier2')
                  else [list(model.parameters())])
        opts = [torch.optim.Adam(g, lr=lr, weight_decay=wd) for g in groups]
    elif kind == 'adamw':
        opts = [torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)]
    elif kind == 'lookahead_radam':
        opts = [Lookahead(torch.optim.RAdam(model.parameters(), lr=lr, weight_decay=wd))]
    else:
        raise ValueError(f'unknown optimiser {kind!r}')

    def lr_at(epoch):
        if recipe['schedule'] == 'cosine':
            lo = recipe['min_lr']
            return lo + (lr - lo) * 0.5 * (1 + math.cos(math.pi * epoch / recipe['epochs']))
        if recipe['schedule'] == 'step':
            return lr * recipe['gamma'] ** sum(epoch >= m for m in recipe['milestones'])
        return lr
    return opts, lr_at


def run_epoch(model, loader, device, opts=None, clip=None):
    """One pass over a loader; trains when optimisers are given. Returns loss and AUROC."""
    training = opts is not None
    model.train(training)
    total, ys, ps = 0.0, [], []
    for x, y in tqdm(loader, leave=False, desc='train' if training else 'val'):
        x, y = x[0].to(device).float(), y.to(device)
        with torch.set_grad_enabled(training):
            a, state = model.attend(x)
            logits, aux = model.pool_with_aux(a, state)
            loss = model.loss(logits, aux, y)
            if training:
                for o in opts:
                    o.zero_grad()
                loss.backward()
                if clip:
                    for o in opts:
                        torch.nn.utils.clip_grad_norm_(
                            [p for g in o.param_groups for p in g['params']], clip)
                for o in opts:
                    o.step()
        total += loss.item()
        ps.append(model.probabilities(logits, aux)[0].detach().cpu().numpy())
        ys.append(int(y))
    return total / max(1, len(ys)), auroc(ys, ps)


def train_fold(cohort, name, recipe, fold, args, out, labels, device):
    """Train one fold and write its checkpoint and history."""
    if args.seed is not None:
        seed = args.seed + fold
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    store = FeatureStore(cohort, args.feature_cache)
    train, val = (fold_slides(cohort, fold, [p], labels) for p in ('train', 'val'))
    store.copy_local([s.features for s in train + val], args.workers)
    gen = torch.Generator().manual_seed(args.seed + fold) if args.seed is not None else None
    loaders = (DataLoader(Bags(train, store), batch_size=1, shuffle=True, generator=gen,
                          num_workers=args.workers),
               DataLoader(Bags(val, store), batch_size=1, shuffle=False, num_workers=args.workers))
    model = FULL_BAG[name](cohort.feature_dim, cohort.n_classes).to(device)
    opts, lr_at = build_optimiser(model, recipe)
    print(f'  fold {fold}: {len(train)} training and {len(val)} validation slides')

    history, best, bad = [], float('inf'), 0
    ckpt = os.path.join(out, 'checkpoints', f'model_fold_{fold}.pt')
    for ep in range(recipe['epochs']):
        for o in opts:
            for g in o.param_groups:
                g['lr'] = lr_at(ep)
        tr_loss, tr_auc = run_epoch(model, loaders[0], device, opts, recipe.get('clip'))
        with torch.no_grad():
            va_loss, va_auc = run_epoch(model, loaders[1], device)
        history.append({'epoch': ep, 'lr': lr_at(ep), 'train_loss': tr_loss, 'train_auroc': tr_auc,
                        'val_loss': va_loss, 'val_auroc': va_auc})
        print(f'  fold {fold} ep {ep}: train {tr_loss:.4f} (AUROC {tr_auc:.4f})  '
              f'val {va_loss:.4f} (AUROC {va_auc:.4f})', flush=True)
        if va_loss < best:
            best, bad = va_loss, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= recipe['patience']:
                break
    with open(os.path.join(out, f'history_fold_{fold}.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    print(f'fold {fold} -> {ckpt}', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-train-mil', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, choices=list(RECIPES))
    p.add_argument('--cohort', required=True)
    p.add_argument('--folds', default='0', help='fold indices, e.g. 0,1 or 0-9')
    p.add_argument('--run', default=None, help="run name; defaults to the model's name")
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--seed', type=int, default=None, help='fold k uses seed + k')
    p.add_argument('--epochs', type=int, default=None, help="maximum epochs; defaults to the recipe's")
    p.add_argument('--feature-cache', default=None, help='local directory for copies of the bags')
    p.add_argument('--workers', type=int, default=4, help='data loader processes')
    p.add_argument('--device', default=None)
    args = p.parse_args(argv)

    cohort = config.load_cohort(args.cohort)
    recipe = dict(RECIPES[args.model])
    if args.epochs is not None:
        recipe['epochs'] = args.epochs
    root = config.output_root(args.output_root)
    out = config.run_dir(root, cohort, args.run or args.model)
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': args.model, 'cohort': cohort.name, 'seed': args.seed, **recipe})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'{args.model} on {cohort.name}: {recipe} -> {out}', flush=True)
    labels = read_labels(cohort)
    for fold in parse_folds(args.folds):
        done = (os.path.join(out, 'checkpoints', f'model_fold_{fold}.pt'),
                os.path.join(out, f'history_fold_{fold}.csv'))
        if all(os.path.exists(d) for d in done):
            print(f'fold {fold}: trained, skipped')
            continue
        train_fold(cohort, args.model, recipe, fold, args, out, labels, device)


if __name__ == '__main__':
    main()
