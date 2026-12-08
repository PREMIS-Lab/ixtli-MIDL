"""Train and evaluate a classifier that sees only the thumbnail of each slide.

The classifier is a ResNet-34 initialised from ImageNet whose last layer gives the classes,
applied to the square thumbnail the selector reads (``--thumbnail-size``, 1024 px by default,
from the cohort's thumbnail cache). It answers whether the label can be read from the
thumbnail without any tile. Training uses random flips and quarter turns, Adam, the
cross-entropy, batches of ``--batch`` thumbnails, and keeps the epoch with the lowest
validation loss, stopping after ``--patience`` epochs without improvement.

Outputs
-------
Under ``<output root>/<cohort>/<run>/`` (default run ``thumbnail``): ``run.yaml``,
``checkpoints/thumbnail_fold_{k}.pt``, ``history_fold_{k}.csv``, and the test predictions in
the layout of ``ixtli-evaluate``: ``evaluation/predictions/fold_{k}_thumbnail.npz`` and
``evaluation/fold_{k}_metrics.csv``, one row with the strategy ``thumbnail`` at budget 0 (no
tile). A fold whose metrics exist is skipped.

Usage::

    python -m ixtli_experiments.train.thumbnail --cohort cohorts/tcga_brca_er/cohort.yaml --folds 0-9 \\
        --seed 32 --output-root /path/to/outputs
"""
import argparse
import csv
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import ThumbnailCache
from ixtli.metrics import auroc, summary
from ixtli.train.ixtli import parse_folds

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_model(n_classes, pretrained=True):
    weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet34(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


def load_thumbnails(thumbs, slides):
    """uint8 thumbnails [n, 3, H, W] and labels of the slides with a thumbnail."""
    images, kept = [], []
    for s in tqdm(slides, desc='thumbnails', leave=False):
        try:
            thumb, _ = thumbs.get(s.slide_id)
        except Exception as e:
            print(f'  {s.slide_id}: no thumbnail ({e}), skipped')
            continue
        images.append(torch.from_numpy(np.ascontiguousarray(thumb)).permute(2, 0, 1))
        kept.append(s)
    return torch.stack(images), kept


def batches(images, labels, size, device, augment=False, order=None):
    """Normalised float batches on the device, with random flips and quarter turns if asked."""
    order = np.arange(len(images)) if order is None else order
    for i in range(0, len(order), size):
        idx = order[i:i + size]
        x = images[idx].to(device).float() / 255.0
        if augment:
            if random.random() < 0.5:
                x = x.flip(3)
            if random.random() < 0.5:
                x = x.flip(2)
            x = torch.rot90(x, random.randint(0, 3), dims=(2, 3))
        yield (x - MEAN.to(device)) / STD.to(device), torch.as_tensor(labels[idx], device=device)


def run_epoch(net, images, labels, args, device, opt=None, order=None):
    """Mean loss, AUROC and class probabilities [n, classes] over one pass."""
    training = opt is not None
    net.train(training)
    total, probs = 0.0, []
    with torch.set_grad_enabled(training):
        for x, y in batches(images, labels, args.batch, device, training, order):
            logits = net(x)
            loss = F.cross_entropy(logits, y)
            if training:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total += loss.item() * len(y)
            probs.append(torch.softmax(logits, 1).detach().cpu().numpy())
    probs = np.concatenate(probs)
    ys = labels if order is None else labels[order]
    return total / len(ys), auroc(list(ys), list(probs)), probs


def train_fold(cohort, args, fold, out, labels, device):
    """Train one fold, then write its checkpoint, history and test predictions."""
    if args.seed is not None:
        seed = args.seed + fold
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    order_rng = np.random.default_rng([args.seed, fold] if args.seed is not None else None)
    thumbs = ThumbnailCache(cohort, config.cache_dir(args.output_root, cohort), args.thumbnail_size)
    data = {}
    for part in ('train', 'val', 'test'):
        slides = fold_slides(cohort, fold, [part], labels)
        thumbs.fill([s.slide_id for s in slides], args.workers)
        images, kept = load_thumbnails(thumbs, slides)
        data[part] = (images, np.array([s.label for s in kept]), kept)
    print(f'  fold {fold}: ' + ', '.join(f'{len(v[2])} {k}' for k, v in data.items()), flush=True)

    net = build_model(cohort.n_classes).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history, best, best_state, bad = [], float('inf'), None, 0
    for ep in range(args.epochs):
        order = order_rng.permutation(len(data['train'][1]))
        tr_loss, tr_auc, _ = run_epoch(net, *data['train'][:2], args, device, opt, order)
        va_loss, va_auc, _ = run_epoch(net, *data['val'][:2], args, device)
        history.append({'epoch': ep, 'train_loss': tr_loss, 'train_auroc': tr_auc,
                        'val_loss': va_loss, 'val_auroc': va_auc})
        print(f'  fold {fold} ep {ep}: train {tr_loss:.4f} (AUROC {tr_auc:.4f})  '
              f'val {va_loss:.4f} (AUROC {va_auc:.4f})', flush=True)
        if va_loss < best:
            best, bad = va_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    torch.save(best_state, os.path.join(out, 'checkpoints', f'thumbnail_fold_{fold}.pt'))
    with open(os.path.join(out, f'history_fold_{fold}.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    net.load_state_dict(best_state)
    images, y, kept = data['test']
    _, _, probs = run_epoch(net, images, y, args, device)
    ev = os.path.join(out, 'evaluation')
    os.makedirs(os.path.join(ev, 'predictions'), exist_ok=True)
    np.savez_compressed(os.path.join(ev, 'predictions', f'fold_{fold}_thumbnail.npz'),
                        probs=probs[None, :, None, :].astype(np.float32), labels=y,
                        slide_ids=np.array([s.slide_id for s in kept]), budgets=np.array([0]))
    row = {'strategy': 'thumbnail', 'k': 0, **summary(y, probs), 'auroc_std': 0.0, 'draws': 1,
           'slides': len(y)}
    pd.DataFrame([row]).to_csv(os.path.join(ev, f'fold_{fold}_metrics.csv'), index=False)
    print(f'fold {fold}: test AUROC {row["auroc"]:.4f}', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-train-thumbnail', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--folds', default='0', help='fold indices, e.g. 0,1 or 0-9')
    p.add_argument('--run', default='thumbnail', help='run name')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--seed', type=int, default=None, help='fold k uses seed + k')
    p.add_argument('--thumbnail-size', type=int, default=1024)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=1e-5)
    p.add_argument('--workers', type=int, default=2, help='threads reading missing thumbnails')
    p.add_argument('--device', default=None)
    args = p.parse_args(argv)

    cohort = config.load_cohort(args.cohort)
    args.output_root = config.output_root(args.output_root)
    out = config.run_dir(args.output_root, cohort, args.run)
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    settings = {k: getattr(args, k) for k in ('seed', 'thumbnail_size', 'batch', 'epochs',
                                               'patience', 'lr', 'weight_decay')}
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'thumbnail', 'cohort': cohort.name, 'arch': 'resnet34',
                            **settings})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'thumbnail classifier on {cohort.name}: {settings} -> {out}', flush=True)
    labels = read_labels(cohort)
    for fold in parse_folds(args.folds):
        if os.path.exists(os.path.join(out, 'evaluation', f'fold_{fold}_metrics.csv')):
            print(f'fold {fold}: evaluated, skipped')
            continue
        train_fold(cohort, args, fold, out, labels, device)


if __name__ == '__main__':
    main()
