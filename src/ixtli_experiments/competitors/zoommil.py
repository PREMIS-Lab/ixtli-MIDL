"""ZoomMIL on three magnifications, 5x -> 10x -> 20x, trained and evaluated on our cohorts.

ZoomMIL (Thandiackal et al., 2022) classifies a slide from every tile of its lowest
magnification and a few tiles zoomed in at the higher ones. At each level the tile features
are projected (``Linear(D, 512) + ReLU + Dropout``) and pooled with gated attention; an
auxiliary gated attention over the same features scores the tiles for zooming, and the ``k``
highest are zoomed: their ``2 x 2`` children at the next magnification form the next level's
bag. The slide representation is the sum of the three pooled vectors, and one linear layer
gives the class logits. In training the selection is the perturbed top-k of Cordonnier et
al. (2021): the mean of the top-k indicators of ``samples`` Gaussian perturbations of the
scores, with a straight-through gradient; at inference it is the hard top-k.

Input
-----
The 5x cells, their 10x children and the 20x tiles come from the cohort's feature files and
the ``competitors`` block of the cohort file (``features_5x``, ``features_10x``); the
hierarchy is derived from the coordinates (``ixtli_experiments.data.multiscale.zoom_hierarchy``). The 5x
level holds every cell; a 10x or 20x child missing from the grid (a position without tissue
at 20x) is a zero row of weight 0: every softmax over tiles is restricted to the existing
children, so they get no attention and are never zoomed while enough existing ones remain.
ZoomMIL's preprocessing instead encodes every child, tissue or not. The zoom
``kron(select, I) @ x`` of the reference code is written as ``einsum`` on the bag reshaped
to ``[N, children, D]``, which gives the same rows.

Cost: a slide costs ``N5 + 4k + 4k`` encoder passes and reads ``4k`` tiles at 20x, so the
budget of a run is ``4k``: 64 tiles for ``k = 16``, 16 for ``k = 4``.

Recipe (the released configuration): Adam, lr 1e-4, betas (0.9, 0.999), no weight decay,
``ReduceLROnPlateau`` on the validation loss (factor 0.8, patience 5), dropout 0.25,
``k_sigma`` 2e-3 with 100 perturbation samples, cross-entropy, one slide per step drawn by
the class-balanced sampler with replacement, at most 100 epochs. The checkpoint is the epoch
with the lowest validation loss, as for CAMELYON16 and CRC in the paper; the released trainer
runs the 100 epochs, here training stops after ``patience`` epochs without improvement (20,
CLAM's), as for the other models of the package.

Outputs
-------
Under ``<output root>/<cohort>/<run>/`` (the run defaults to ``zoommil_k<k>``): ``run.yaml``,
``checkpoints/model_fold_{k}.pt``, ``history_fold_{k}.csv``. A fold whose checkpoint and
history both exist is skipped. The evaluation writes, under ``<run>/evaluation``,
``predictions/fold_{k}_zoommil.npz`` (``probs`` [budgets, slides, 1, classes], ``labels``,
``slide_ids``, ``budgets`` = 4k, and per slide the tiles encoded at each magnification:
``tiles_5x``, ``tiles_10x`` and ``tiles_20x``), ``fold_{k}_metrics.csv`` with the strategy
``zoommil`` at budget 4k, and ``evaluation.yaml`` with the settings and the encoder passes
per magnification.

References
----------
Thandiackal, K. et al. Differentiable zooming for multiple instance learning on whole-slide
images. ECCV 2022.
Cordonnier, J.-B. et al. Differentiable patch selection for image recognition. CVPR 2021.

Usage::

    python -m ixtli_experiments.competitors.zoommil train --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --folds 0-9 --seed 32 --k 16 --output-root /path/to/outputs
    python -m ixtli_experiments.competitors.zoommil evaluate --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --run zoommil_k16 --folds 0-9 --output-root /path/to/outputs
"""
import argparse
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ixtli import config
from ixtli_experiments.competitors.common import (balanced_sampler, peak_memory, read_features, save_predictions,
                                      seed_all, write_history, write_metrics)
from ixtli.data.cohort import fold_slides, read_labels
from ixtli_experiments.data.multiscale import zoom_hierarchy
from ixtli_experiments.evaluate.degradation import read_run, resolve_run
from ixtli.metrics import auroc
from ixtli.models.heads import restricted_softmax
from ixtli.models.mil import GatedAttention
from ixtli.train.ixtli import parse_folds

STRATEGY = 'zoommil'
LEVELS = ('5x', '10x', '20x')
RECIPE = {'lr': 1e-4, 'betas': [0.9, 0.999], 'weight_decay': 0.0, 'scheduler_factor': 0.8,
          'scheduler_patience': 5, 'epochs': 100, 'patience': 20, 'dropout': 0.25,
          'sigma': 2e-3, 'samples': 100, 'hidden': 512, 'attention_hidden': 256}


class PerturbedTopK(torch.autograd.Function):
    """Perturbed top-k of Cordonnier et al. (2021) for one bag of scores.

    The forward value is the mean over ``samples`` Gaussian perturbations of the scores of
    the one-hot indicators of the top k, [k, N] with the k rows in index order; the backward
    pass is the expected gradient of the perturbed optimiser, as in ZoomMIL's code.
    """

    @staticmethod
    def forward(ctx, scores, k, samples, sigma):
        noise = torch.randn(samples, scores.numel(), device=scores.device, dtype=scores.dtype)
        perturbed = scores.unsqueeze(0) + sigma * noise                     # [S, N]
        idx = torch.topk(perturbed, k, dim=-1, sorted=False).indices.sort(dim=-1).values
        one_hot = F.one_hot(idx, scores.numel()).to(scores.dtype)           # [S, k, N]
        ctx.samples, ctx.sigma = samples, sigma
        ctx.save_for_backward(one_hot, noise)
        return one_hot.mean(dim=0)

    @staticmethod
    def backward(ctx, grad_output):
        one_hot, noise = ctx.saved_tensors
        expected = torch.einsum('skn,sn->kn', one_hot, noise) / ctx.samples / ctx.sigma
        return (grad_output * expected).sum(dim=0), None, None, None


class ZoomMIL(nn.Module):
    """ZoomMIL on three magnifications.

    Parameters
    ----------
    in_dim, n_classes : int
    k : int
        Tiles zoomed at each level; ``min(k, N)`` when a level has fewer.
    hidden, attention_hidden : int
        Widths of the projected features and of the attention's hidden layer.
    dropout : float
        Dropout after each projection and inside every attention.
    sigma : float
        Scale of the Gaussian perturbations of the selection scores in training.
    samples : int
        Perturbations averaged by the perturbed top-k.
    """

    def __init__(self, in_dim, n_classes, k=16, hidden=512, attention_hidden=256, dropout=0.25,
                 sigma=2e-3, samples=100):
        super().__init__()
        self.k, self.sigma, self.samples = k, sigma, samples
        self.project = nn.ModuleList([nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
                                      for _ in LEVELS])
        self.attention = nn.ModuleList([GatedAttention(hidden, attention_hidden, dropout) for _ in LEVELS])
        self.zoom_attention = nn.ModuleList([GatedAttention(hidden, attention_hidden, dropout) for _ in LEVELS[:-1]])
        self.classifier = nn.Linear(hidden, n_classes)

    def select(self, p):
        """Selection indicators [min(k, N), N] of a distribution p [N] over the level's tiles."""
        k = min(self.k, p.numel())
        if self.training:
            return PerturbedTopK.apply(p, k, self.samples, self.sigma)
        idx = torch.topk(p, k).indices.sort().values
        return F.one_hot(idx, p.numel()).to(p.dtype)

    @staticmethod
    def zoom(s, x, w):
        """Children of the selected tiles: ``x`` [N, children, D] and ``w`` [N, children]
        become [k * children, D] and [k * children] under the indicators ``s`` [k, N]."""
        return (torch.einsum('kn,npd->kpd', s, x).reshape(-1, x.shape[-1]),
                (s @ w).reshape(-1))

    def forward(self, x1, x2, x3, w2=None, w3=None):
        """Class logits [1, n_classes] of a slide and the tiles its inference touched.

        Parameters
        ----------
        x1 : Tensor [N1, D]
            Features of every 5x cell.
        x2 : Tensor [N1, 4, D]
            Features of the 10x children of each 5x cell, in row-major order in the cell.
        x3 : Tensor [N1, 16, D]
            Features of the 20x tiles under each 5x cell, grouped by 10x child.
        w2, w3 : Tensor [N1, 4] and [N1, 16], optional
            1 for an existing child, 0 for a missing one; every child exists by default.

        Returns
        -------
        logits : Tensor [1, n_classes]
        tiles : dict
            ``tiles_10x`` and ``tiles_20x``, the existing tiles among the zoomed ones (a sum
            of indicators, fractional in training).
        """
        n1, d = x1.shape
        w2 = x1.new_ones(n1, 4) if w2 is None else w2
        w3 = x1.new_ones(n1, 16) if w3 is None else w3
        h1 = self.project[0](x1)
        m1 = torch.softmax(self.attention[0](h1), dim=0) @ h1
        s1 = self.select(torch.softmax(self.zoom_attention[0](h1), dim=0))         # [k1, N1]
        x2, w2 = self.zoom(s1, x2, w2)                                              # [4 k1, D]
        x3, w3 = self.zoom(s1, x3, w3)                                              # [16 k1, D]
        h2 = self.project[1](x2)
        m2 = restricted_softmax(self.attention[1](h2), w2) @ h2
        s2 = self.select(restricted_softmax(self.zoom_attention[1](h2), w2))        # [k2, 4 k1]
        x3, w3 = self.zoom(s2, x3.reshape(-1, 4, d), w3.reshape(-1, 4))             # [4 k2, D]
        h3 = self.project[2](x3)
        m3 = restricted_softmax(self.attention[2](h3), w3) @ h3
        logits = self.classifier(m1 + m2 + m3).unsqueeze(0)
        return logits, {'tiles_10x': w2.sum(), 'tiles_20x': w3.sum()}


def read_bag(cohort, slide):
    """The three levels of one slide, as :meth:`ZoomMIL.forward` takes them.

    Returns
    -------
    x1, x2, x3 : ndarray
        [N5, D], [N5, 4, D] and [N5, 16, D] in the dtype of the feature files, zero rows
        where a child is missing.
    w2, w3 : ndarray of float32
        [N5, 4] and [N5, 16], 1 where the child exists.
    """
    with h5py.File(slide.features, 'r') as f:
        f20 = f[cohort.feature_key][:]
    with h5py.File(cohort.coords_path(slide.slide_id), 'r') as f:
        c20 = np.asarray(f['coords'][:], dtype=np.int64)
        size0 = f['coords'].attrs.get('patch_size_level0')
    f10, c10, _ = read_features(cohort.competitor_path('features_10x', slide.slide_id))
    f5, c5, attrs5 = read_features(cohort.competitor_path('features_5x', slide.slide_id))
    size0 = int(size0) if size0 is not None else int(attrs5['patch_size_level0']) // 4
    if len(f20) != len(c20):
        raise ValueError(f'{slide.slide_id}: {len(f20)} features and {len(c20)} coordinates at 20x')
    rows10, rows20 = zoom_hierarchy(c5, c10, c20, size0)
    x2 = f10[np.maximum(rows10, 0)]
    x2[rows10 < 0] = 0
    x3 = f20[np.maximum(rows20, 0)]
    x3[rows20 < 0] = 0
    return f5, x2, x3, (rows10 >= 0).astype(np.float32), (rows20 >= 0).astype(np.float32)


class ZoomBags(Dataset):
    """Hierarchical bags and labels of a list of slides, one slide per item."""

    def __init__(self, cohort, slides):
        self.cohort, self.slides = cohort, slides

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, i):
        s = self.slides[i]
        return tuple(torch.from_numpy(a) for a in read_bag(self.cohort, s)) + (s.label,)


def to_device(batch, device):
    """One slide of a loader batch as float tensors on the device, and its label."""
    *parts, y = batch
    return [t[0].to(device).float() for t in parts], y.to(device)


def run_epoch(model, loader, device, opt=None):
    """One pass over a loader; trains when an optimiser is given. Returns loss and AUROC."""
    training = opt is not None
    model.train(training)
    total, ys, ps = 0.0, [], []
    for batch in tqdm(loader, leave=False, desc='train' if training else 'val'):
        parts, y = to_device(batch, device)
        with torch.set_grad_enabled(training):
            logits, _ = model(*parts)
            loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                opt.step()
                opt.zero_grad()
        total += loss.item()
        ps.append(torch.softmax(logits, 1)[0].detach().cpu().numpy())
        ys.append(int(y))
    return total / max(1, len(ys)), auroc(ys, ps)


def build_model(cohort, recipe, k):
    return ZoomMIL(cohort.feature_dim, cohort.n_classes, k=k, hidden=recipe['hidden'],
                   attention_hidden=recipe['attention_hidden'], dropout=recipe['dropout'],
                   sigma=recipe['sigma'], samples=recipe['samples'])


def train_fold(cohort, recipe, fold, args, out, labels, device):
    """Train one fold and write its checkpoint and history."""
    if args.seed is not None:
        seed_all(args.seed + fold)
    train, val = (fold_slides(cohort, fold, [p], labels) for p in ('train', 'val'))
    gen = torch.Generator().manual_seed(args.seed + fold) if args.seed is not None else None
    sampler = balanced_sampler([s.label for s in train], gen)
    loaders = (DataLoader(ZoomBags(cohort, train), batch_size=1, sampler=sampler, num_workers=args.workers),
               DataLoader(ZoomBags(cohort, val), batch_size=1, shuffle=False, num_workers=args.workers))
    model = build_model(cohort, recipe, args.k).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=recipe['lr'], betas=tuple(recipe['betas']),
                           weight_decay=recipe['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=recipe['scheduler_factor'], patience=recipe['scheduler_patience'])
    print(f'  fold {fold}: {len(train)} training and {len(val)} validation slides', flush=True)

    history, best, bad = [], float('inf'), 0
    ckpt = os.path.join(out, 'checkpoints', f'model_fold_{fold}.pt')
    for ep in range(recipe['epochs']):
        t0 = time.time()
        tr_loss, tr_auc = run_epoch(model, loaders[0], device, opt)
        with torch.no_grad():
            va_loss, va_auc = run_epoch(model, loaders[1], device)
        scheduler.step(va_loss)
        history.append({'epoch': ep, 'lr': opt.param_groups[0]['lr'], 'train_loss': tr_loss,
                        'train_auroc': tr_auc, 'val_loss': va_loss, 'val_auroc': va_auc,
                        'seconds': round(time.time() - t0, 1)})
        print(f'  fold {fold} ep {ep}: train {tr_loss:.4f} (AUROC {tr_auc:.4f})  '
              f'val {va_loss:.4f} (AUROC {va_auc:.4f})  {history[-1]["seconds"]:.0f} s', flush=True)
        if va_loss < best:
            best, bad = va_loss, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= recipe['patience']:
                break
    write_history(os.path.join(out, f'history_fold_{fold}.csv'), history)
    mem = peak_memory(device)
    print(f'fold {fold} -> {ckpt}' + (f'  (peak GPU memory {mem:.2f} GB)' if mem else ''), flush=True)


def train(args):
    cohort = config.load_cohort(args.cohort)
    recipe = {**RECIPE, **cohort.competitor_settings('zoommil')}
    if args.epochs is not None:
        recipe['epochs'] = args.epochs
    root = config.output_root(args.output_root)
    out = config.run_dir(root, cohort, args.run or f'zoommil_k{args.k}')
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'zoommil', 'cohort': cohort.name, 'seed': args.seed, 'k': args.k,
                            'levels': list(LEVELS), **recipe})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'zoommil (k = {args.k}) on {cohort.name}: {recipe} -> {out}', flush=True)
    labels = read_labels(cohort)
    for fold in parse_folds(args.folds):
        done = (os.path.join(out, 'checkpoints', f'model_fold_{fold}.pt'),
                os.path.join(out, f'history_fold_{fold}.csv'))
        if all(os.path.exists(d) for d in done):
            print(f'fold {fold}: trained, skipped')
            continue
        train_fold(cohort, recipe, fold, args, out, labels, device)


def cells_5x_mean(cohort, labels):
    """Mean number of 5x cells per labelled slide of the cohort, the encoder passes at 5x."""
    counts = []
    for sid in sorted(labels):
        path = cohort.competitor_path('features_5x', sid)
        if os.path.exists(path):
            with h5py.File(path, 'r') as f:
                counts.append(int(f['features'].shape[0]))
    return round(float(np.mean(counts)), 1) if counts else float('nan')


def evaluate_fold(cohort, run, ks, fold, args, out, labels, device):
    """Predictions of the test slides of one fold at each k, if not written yet."""
    if os.path.exists(os.path.join(out, 'predictions', f'fold_{fold}_{STRATEGY}.npz')):
        return
    model = build_model(cohort, run, run['k']).to(device)
    ckpt = os.path.join(args.run_dir, 'checkpoints', f'model_fold_{fold}.pt')
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.eval()
    slides = fold_slides(cohort, fold, [args.partition], labels)
    probs, kept, tiles = [], [], {'tiles_5x': [], 'tiles_10x': [], 'tiles_20x': []}
    for slide in tqdm(slides, desc=f'fold {fold}'):
        try:
            parts = [torch.from_numpy(a).to(device).float() for a in read_bag(cohort, slide)]
        except (OSError, ValueError) as e:
            print(f'  {slide.slide_id}: {e}, skipped')
            continue
        per_k, n10, n20 = [], [], []
        with torch.no_grad():
            for k in ks:
                model.k = k
                logits, used = model(*parts)
                per_k.append(torch.softmax(logits, 1)[0].cpu().numpy())
                n10.append(int(round(used['tiles_10x'].item())))
                n20.append(int(round(used['tiles_20x'].item())))
        probs.append(np.stack(per_k))
        kept.append(slide)
        tiles['tiles_5x'].append(parts[0].shape[0])
        tiles['tiles_10x'].append(n10)
        tiles['tiles_20x'].append(n20)
    save_predictions(out, fold, STRATEGY, np.stack(probs, axis=1), kept, [4 * k for k in ks],
                     tiles_5x=np.array(tiles['tiles_5x']),
                     tiles_10x=np.array(tiles['tiles_10x']).T, tiles_20x=np.array(tiles['tiles_20x']).T)


def evaluate(args):
    cohort = config.load_cohort(args.cohort)
    root = config.output_root(args.output_root)
    args.run_dir = resolve_run(root, cohort, args.run)
    run = read_run(args.run_dir)
    if run.get('model') != 'zoommil':
        raise SystemExit(f'{args.run_dir} is not a zoommil run')
    ks = [int(k) for k in args.k.split(',')] if args.k else [int(run['k'])]
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    out = args.out or os.path.join(args.run_dir, 'evaluation')
    os.makedirs(out, exist_ok=True)
    labels = read_labels(cohort)
    settings = {'cohort': cohort.name, 'partition': args.partition, 'strategies': [STRATEGY],
                'k': ks, 'budgets': [4 * k for k in ks], 'draws': 1, 'levels': list(LEVELS),
                'classifier': os.path.join(args.run_dir, 'checkpoints', 'model_fold_{fold}.pt'),
                'encoder_passes': {'5x': 'every 5x cell of the slide', '10x': [4 * k for k in ks],
                                   '20x': [4 * k for k in ks]},
                'tiles_5x_mean': cells_5x_mean(cohort, labels)}
    config.record_settings(os.path.join(out, 'evaluation.yaml'), settings)
    print(f'evaluation of {args.run_dir} on {args.partition}, k {ks} -> {out}', flush=True)
    for fold in parse_folds(args.folds):
        evaluate_fold(cohort, run, ks, fold, args, out, labels, device)
        df = write_metrics(out, fold, [STRATEGY])
        print(f'fold {fold}: ' + ', '.join(f'k {r.k}: AUROC {r.auroc:.3f}' for r in df.itertuples()),
              flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-zoommil', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train', help='train the folds')
    t.add_argument('--cohort', required=True)
    t.add_argument('--folds', default='0', help='fold indices, e.g. 0,1 or 0-9')
    t.add_argument('--k', type=int, default=16, help='tiles zoomed per level; the budget at 20x is 4k')
    t.add_argument('--run', default=None, help='run name; defaults to zoommil_k<k>')
    t.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    t.add_argument('--seed', type=int, default=None, help='fold k uses seed + k')
    t.add_argument('--epochs', type=int, default=None, help="maximum epochs; defaults to the recipe's")
    t.add_argument('--workers', type=int, default=4, help='data loader processes')
    t.add_argument('--device', default=None)
    e = sub.add_parser('evaluate', help='classify the slides of a partition with the trained folds')
    e.add_argument('--cohort', required=True)
    e.add_argument('--run', required=True, help='run name under the output root, or a path')
    e.add_argument('--folds', default='0-9', help='fold indices, e.g. 0,1 or 0-9')
    e.add_argument('--k', default=None, help="comma-separated k to zoom at inference; the run's k by default")
    e.add_argument('--partition', default='test', choices=['train', 'val', 'test'])
    e.add_argument('--out', default=None, help='output directory, default <run>/evaluation')
    e.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    e.add_argument('--device', default=None)
    args = p.parse_args(argv)
    (train if args.command == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
