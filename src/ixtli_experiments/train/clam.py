"""Train the baseline CLAM-SB or CLAM-MB on every tile of each slide.

The baseline is CLAM-SB (Lu et al., 2021), or with ``--model clam_mb`` CLAM-MB, which has one
attention branch and one bag classifier per class (``ixtli.models.heads.CLAMMB``), trained
with the recipe of its reference implementation: Adam with weight decay, one slide per step, the bag cross-entropy mixed
with the instance clustering loss by the bag weight, and early stopping on the validation
bag loss that may stop only after ``stop_epoch``. The recipe is read from the ``baseline``
block of the cohort file; the defaults are CLAM's.

=================  =======  ==============================================================
key                default  meaning
=================  =======  ==============================================================
``lr``             1e-4     Adam learning rate
``weight_decay``   1e-5     Adam weight decay
``dropout``        0.25     dropout after the projection and in the attention
``bag_weight``     0.7      weight of the bag loss; the instance loss gets the rest
``inst_loss``      ce       instance loss, ``ce`` or ``svm`` (smooth top-1 SVM)
``k_sample``       8        tiles of highest and of lowest attention per instance step
``subtyping``      false    also train the other classes' instance classifiers
``epochs``         200      maximum number of epochs
``patience``       20       epochs without improvement before stopping
``stop_epoch``     50       earliest epoch at which training may stop
=================  =======  ==============================================================

Outputs
-------
Under ``<output root>/<cohort>/<run>/``: ``run.yaml`` with the recipe,
``checkpoints/clam_fold_{k}.pt`` (the epoch with the lowest validation loss) and
``history_fold_{k}.csv``. A fold whose checkpoint and history both exist is skipped.

References
----------
Lu, M. Y. et al. Data-efficient and weakly supervised computational pathology on
whole-slide images. Nature Biomedical Engineering 5, 555-570, 2021.

Usage::

    ixtli-train-clam --cohort cohorts/tcga_brca_er/cohort.yaml --folds 0-9 --seed 0 \\
        --output-root /path/to/outputs
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ixtli import config
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import FeatureStore
from ixtli.metrics import auroc
from ixtli.models.heads import CLAMMB
from ixtli.models.mil import CLAMSB
from ixtli.train.ixtli import parse_folds

RECIPE = {'lr': 1e-4, 'weight_decay': 1e-5, 'dropout': 0.25, 'bag_weight': 0.7,
          'inst_loss': 'ce', 'k_sample': 8, 'subtyping': False, 'epochs': 200,
          'patience': 20, 'stop_epoch': 50}


class Bags(Dataset):
    """Feature bags and labels of a list of slides, read one bag per item."""

    def __init__(self, slides, store):
        self.slides, self.store = slides, store

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, i):
        s = self.slides[i]
        return torch.from_numpy(self.store.read(s.features)), s.label


def recipe_of(cohort):
    unknown = set(cohort.baseline) - set(RECIPE)
    if unknown:
        raise SystemExit(f'{cohort.name}: unknown baseline keys {sorted(unknown)}')
    return {**RECIPE, **cohort.baseline}


def build_model(cohort, recipe, device, model='clam_sb'):
    if recipe['inst_loss'] == 'svm':
        from ixtli_experiments.vendored.smooth_topk import SmoothTop1SVM
        inst = SmoothTop1SVM(n_classes=2).to(device)
    elif recipe['inst_loss'] == 'ce':
        inst = nn.CrossEntropyLoss()
    else:
        raise SystemExit(f"inst_loss must be 'ce' or 'svm', got {recipe['inst_loss']!r}")
    cls = {'clam_sb': CLAMSB, 'clam_mb': CLAMMB}[model]
    return cls(cohort.feature_dim, cohort.n_classes, dropout=recipe['dropout'],
               k_sample=recipe['k_sample'], subtyping=recipe['subtyping'],
               instance_loss=inst).to(device)


def run_epoch(model, loader, recipe, device, opt=None):
    """One pass over a loader; trains when an optimiser is given.

    Returns the mean bag loss, the mean instance loss and the AUROC.
    """
    training = opt is not None
    model.train(training)
    bag_total = inst_total = 0.0
    ys, ps = [], []
    for x, y in tqdm(loader, leave=False, desc='train' if training else 'val'):
        x, y = x[0].to(device).float(), y.to(device)
        with torch.set_grad_enabled(training):
            a, state = model.attend(x)
            logits = model.pool(a, state)
            bag = F.cross_entropy(logits, y)
            inst = model.instance_loss(a, state, int(y))
            if training:
                loss = recipe['bag_weight'] * bag + (1 - recipe['bag_weight']) * inst
                opt.zero_grad()
                loss.backward()
                opt.step()
        bag_total += bag.item()
        inst_total += inst.item()
        ps.append(torch.softmax(logits, 1)[0].detach().cpu().numpy())
        ys.append(int(y))
    n = max(1, len(ys))
    return bag_total / n, inst_total / n, auroc(ys, ps)


def train_fold(cohort, recipe, fold, args, out, labels, device):
    """Train one fold and write its checkpoint and history."""
    if args.seed is not None:
        torch.manual_seed(args.seed + fold)
        np.random.seed(args.seed + fold)
    store = FeatureStore(cohort, args.feature_cache)
    train, val = (fold_slides(cohort, fold, [p], labels) for p in ('train', 'val'))
    store.copy_local([s.features for s in train + val], args.workers)
    gen = torch.Generator().manual_seed(args.seed + fold) if args.seed is not None else None
    loaders = (DataLoader(Bags(train, store), batch_size=1, shuffle=True, generator=gen,
                          num_workers=args.workers),
               DataLoader(Bags(val, store), batch_size=1, shuffle=False, num_workers=args.workers))
    model = build_model(cohort, recipe, device, args.model)
    opt = torch.optim.Adam(model.parameters(), lr=recipe['lr'], weight_decay=recipe['weight_decay'])
    print(f'  fold {fold}: {len(train)} training and {len(val)} validation slides')

    history, best, bad = [], float('inf'), 0
    ckpt = os.path.join(out, 'checkpoints', f'clam_fold_{fold}.pt')
    for ep in range(recipe['epochs']):
        tr_bag, tr_inst, tr_auc = run_epoch(model, loaders[0], recipe, device, opt)
        with torch.no_grad():
            va_bag, va_inst, va_auc = run_epoch(model, loaders[1], recipe, device)
        history.append({'epoch': ep, 'train_loss': tr_bag, 'train_instance_loss': tr_inst,
                        'train_auroc': tr_auc, 'val_loss': va_bag,
                        'val_instance_loss': va_inst, 'val_auroc': va_auc})
        print(f'  fold {fold} ep {ep}: train {tr_bag:.4f} (instance {tr_inst:.4f}, AUROC '
              f'{tr_auc:.4f})  val {va_bag:.4f} (AUROC {va_auc:.4f})', flush=True)
        # CLAM keeps the latest epoch whose validation loss is at most the best so far.
        if va_bag <= best:
            best, bad = va_bag, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= recipe['patience'] and ep > recipe['stop_epoch']:
                break
    with open(os.path.join(out, f'history_fold_{fold}.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)
    print(f'fold {fold} -> {ckpt}', flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-train-clam', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--folds', default='0', help='fold indices, e.g. 0,1 or 0-9')
    p.add_argument('--model', default='clam_sb', choices=['clam_sb', 'clam_mb'])
    p.add_argument('--run', default=None, help="run name; defaults to 'clam' or 'clam_mb'")
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--seed', type=int, default=None, help='fold k uses seed + k')
    p.add_argument('--feature-cache', default=None, help='local directory for copies of the bags')
    p.add_argument('--workers', type=int, default=4, help='data loader processes')
    p.add_argument('--device', default=None)
    args = p.parse_args(argv)
    if args.run is None:
        args.run = 'clam' if args.model == 'clam_sb' else args.model

    cohort = config.load_cohort(args.cohort)
    recipe = recipe_of(cohort)
    root = config.output_root(args.output_root)
    out = config.run_dir(root, cohort, args.run)
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': args.model, 'cohort': cohort.name, 'seed': args.seed, **recipe})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'{args.model} on {cohort.name}: {recipe} -> {out}', flush=True)
    labels = read_labels(cohort)
    for fold in parse_folds(args.folds):
        done = (os.path.join(out, 'checkpoints', f'clam_fold_{fold}.pt'),
                os.path.join(out, f'history_fold_{fold}.csv'))
        if all(os.path.exists(d) for d in done):
            print(f'fold {fold}: trained, skipped')
            continue
        train_fold(cohort, recipe, fold, args, out, labels, device)


if __name__ == '__main__':
    main()
