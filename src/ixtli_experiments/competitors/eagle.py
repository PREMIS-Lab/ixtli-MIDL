"""EAGLE, efficient approach for guided local examination, ported from its released code and run
on our cohorts.

EAGLE (Neidlinger et al., 2026) classifies a slide from the mean feature of the K tiles that a
pretrained slide encoder, CHIEF, attends to most. The selection is task-agnostic: CHIEF's gated
attention network is used as released and is not trained; only a small MLP on the slide
embedding is trained for each task. The method runs in two steps:

select
    CHIEF's attention network (Wang et al., 2024) scores every 20x tile from its CTransPath
    features (``scripts/encode_jpeg_tiles.py``). For each budget K, the slide's embedding is the
    mean of the features of the K tiles of highest attention logit (every tile when the slide
    has fewer). The scores do not depend on the task or the fold, so each slide is scored once.
train
    For each budget K, an MLP (linear 768 to 256, SiLU, dropout 0.5, linear to the classes) on
    the embeddings, trained and evaluated on each fold: the strategy ``eagle``, one budget per
    K, at the budgets of the degradation curve and at 25, the budget of the paper.

The recipe is that of the released classifier (``classifiers/mlp_classifier.py``, fastai):
AdamW with weight decay 1e-2 on every parameter, batches of 64 slides, 32 epochs of fastai's
one-cycle schedule (learning rate from 4e-6 up to 1e-4 over the first quarter of the steps and
down to 1e-9 by cosine, the first moment coefficient from 0.95 to 0.85 and back), cross-entropy
weighted by ``n / (C n_c)`` over the training slides, the checkpoint of lowest validation loss
(unweighted mean cross-entropy, as fastai computes it with validation batches of one slide) and
early stopping after 8 epochs without improvement. CHIEF's weights are those of the released
model, ``CHIEF_pretraining.pth``; CTransPath's are the original ones, ``ctranspath.pth``, which
EAGLE takes from STAMP.

The adaptations to the comparison: the tile encoder of the embedding is the frozen encoder of
every method, CONCH v1.5, in place of the paper's Virchow2; the tiles are those of the 20x
features of the cohort (the paper's main setting reads them at 2 microns per pixel, and also
reports 0.5); a slide is a sample, as in every method of the comparison, where the paper pools
the slides of a patient; the folds are the cohort's.

Input
-----
The 20x features of the cohort and the ``features_ctranspath`` files of the ``competitors``
block of the cohort file, one tile per row of the feature file.

Outputs
-------
Under ``<output root>/<cohort>/<run>/`` (the run defaults to ``eagle``): ``run.yaml``,
``embeddings/{slide_id}.h5`` (CHIEF's attention logits of every tile and the embedding of every
budget), ``checkpoints/`` (``mlp_k{K}_fold_{k}.pt``), ``history/`` and the test predictions in
the evaluation layout of the package under ``evaluation``. Every step skips what is written.

References
----------
Neidlinger, P. et al. A deep learning framework for efficient pathology image analysis. Nature
Communications 17, 5740 (2026).
Wang, X. et al. A pathology foundation model for cancer diagnosis and prognosis prediction.
Nature 634, 970-978 (2024).
Wang, X. et al. Transformer-based unsupervised contrastive learning for histopathological image
classification. Medical Image Analysis 81, 102559 (2022).

Usage, with a cohort file that has the competitors block::

    python -m ixtli_experiments.competitors.eagle select --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --chief /path/to/CHIEF_pretraining.pth --shard 0/4
    python -m ixtli_experiments.competitors.eagle train --cohort cohorts/tcga_brca_er/cohort.yaml
"""
import argparse
import math
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ixtli import config
from ixtli_experiments.competitors.common import save_atomic, save_predictions, seed_all, write_history, write_metrics
from ixtli.data.cohort import fold_slides, read_labels
from ixtli_experiments.evaluate.degradation import BUDGETS as DEGRADATION_BUDGETS
from ixtli.metrics import auroc
from ixtli.train.ixtli import parse_folds

RECIPE = {'hidden': 256, 'dropout': 0.5, 'epochs': 32, 'batch': 64, 'lr_max': 1e-4, 'div': 25.0,
          'div_final': 1e5, 'pct_start': 0.25, 'moms': [0.95, 0.85, 0.95], 'weight_decay': 1e-2,
          'patience': 8}
STRATEGIES = ['eagle']
# The budgets of the degradation curve and the 25 tiles of the paper.
BUDGETS = tuple(sorted({b for b in DEGRADATION_BUDGETS if b > 0} | {25}, reverse=True))


class GatedAttention(nn.Module):
    """CLAM's gated attention, ``W_c (tanh(W_a h) * sigmoid(W_b h))``, with CHIEF's names."""

    def __init__(self, dim=512, hidden=256):
        super().__init__()
        self.attention_a = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Dropout(0.25))
        self.attention_b = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid(), nn.Dropout(0.25))
        self.attention_c = nn.Linear(hidden, 1)

    def forward(self, h):
        return self.attention_c(self.attention_a(h) * self.attention_b(h))


class ChiefAttention(nn.Module):
    """The attention network of CHIEF's slide encoder (size ``small``): CTransPath features
    [N, 768] to attention logits [N], before the softmax. Its parameters carry the names of the
    released checkpoint, whose other parts (classifiers, text projection) are not used."""

    def __init__(self):
        super().__init__()
        self.attention_net = nn.Sequential(nn.Linear(768, 512), nn.ReLU(), nn.Dropout(0.25), GatedAttention())

    def forward(self, h):
        return self.attention_net(h)[:, 0]


def load_chief(path, device):
    state = torch.load(path, map_location='cpu', weights_only=True)
    model = ChiefAttention()
    own = model.state_dict()
    missing = [k for k in own if k not in state]
    if missing:
        raise SystemExit(f'{path}: no {missing}')
    model.load_state_dict({k: state[k] for k in own})
    return model.to(device).eval()


class Classifier(nn.Module):
    """EAGLE's MLP on a slide embedding."""

    def __init__(self, dim, n_classes, hidden=RECIPE['hidden'], dropout=RECIPE['dropout']):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, x):
        return self.fc(x)


def top_tiles(logits, k):
    """Rows of the ``min(k, N)`` tiles of highest attention logit, as ``torch.topk`` orders them."""
    return torch.topk(logits, min(k, len(logits))).indices


def embeddings_path(out, slide_id):
    return os.path.join(out, 'embeddings', f'{slide_id}.h5')


def every_slide(cohort, folds, labels):
    """Slides of every partition of the given folds, sorted by id."""
    seen = {}
    for k in folds:
        for s in fold_slides(cohort, k, ['train', 'val', 'test'], labels):
            seen[s.slide_id] = s
    return [seen[s] for s in sorted(seen)]


def select(args, cohort, out, labels, device):
    if not args.chief:
        raise SystemExit('select needs --chief, the CHIEF_pretraining.pth checkpoint')
    chief = load_chief(args.chief, device)
    i, n = (int(v) for v in args.shard.split('/'))
    slides = every_slide(cohort, args.folds, labels)[i::n]
    todo = [s for s in slides if not os.path.exists(embeddings_path(out, s.slide_id))]
    print(f'shard {i}/{n}: {len(slides)} slides, {len(todo)} to embed', flush=True)
    t0 = time.time()
    for j, s in enumerate(todo):
        with h5py.File(cohort.competitor_path('features_ctranspath', s.slide_id), 'r') as f:
            ctp = torch.from_numpy(f['features'][:].astype(np.float32))
            ctp_coords = f['coords'][:]
        with h5py.File(s.features, 'r') as f:
            feats = torch.from_numpy(f[cohort.feature_key][:].astype(np.float32))
            coords = f['coords'][:] if 'coords' in f else None
        if len(ctp) != len(feats) or (coords is not None and not np.array_equal(coords, ctp_coords)):
            raise SystemExit(f'{s.slide_id}: {len(ctp)} CTransPath tiles do not match {len(feats)} features')
        with torch.no_grad():
            logits = chief(ctp.to(device)).float().cpu()
        emb = torch.stack([feats[top_tiles(logits, b)].mean(0) for b in args.budgets])
        path = embeddings_path(out, s.slide_id)
        tmp = f'{path}.{os.getpid()}.part'
        with h5py.File(tmp, 'w') as f:
            f.create_dataset('attention', data=logits.numpy())
            e = f.create_dataset('embeddings', data=emb.numpy())
            e.attrs['budgets'] = np.array(args.budgets)
        os.replace(tmp, path)
        if (j + 1) % 50 == 0 or j + 1 == len(todo):
            print(f'  {j + 1}/{len(todo)} embedded, {time.time() - t0:.0f} s', flush=True)


def one_cycle(pos, start, middle, end, pct=RECIPE['pct_start']):
    """fastai's ``combined_cos``: cosine from ``start`` to ``middle`` over the first ``pct`` of
    training, then from ``middle`` to ``end``."""
    if pos < pct:
        p, a, b = pos / pct, start, middle
    else:
        p, a, b = (pos - pct) / (1 - pct), middle, end
    return a + (1 + math.cos(math.pi * (1 - p))) * (b - a) / 2


def fit(x, y, val_x, val_y, n_classes, seed, ckpt, history, name):
    """Train one MLP with EAGLE's recipe; return its lowest validation loss."""
    r = RECIPE
    seed_all(seed)
    model = Classifier(x.shape[1], n_classes)
    counts = np.bincount(y.numpy(), minlength=n_classes)
    present = counts > 0
    weight = torch.zeros(n_classes)
    weight[present] = torch.as_tensor(len(y) / (present.sum() * counts[present]), dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=r['lr_max'], weight_decay=r['weight_decay'])
    gen = torch.Generator().manual_seed(seed)
    steps = math.ceil(len(x) / r['batch'])
    total = r['epochs'] * steps
    best, best_state, wait, rows, step = math.inf, None, 0, [], 0
    for epoch in range(r['epochs']):
        model.train()
        order = torch.randperm(len(x), generator=gen)
        losses = []
        for c in range(0, len(x), r['batch']):
            pos = step / total
            lr = one_cycle(pos, r['lr_max'] / r['div'], r['lr_max'], r['lr_max'] / r['div_final'])
            mom = one_cycle(pos, *r['moms'])
            for g in opt.param_groups:
                g['lr'], g['betas'] = lr, (mom, g['betas'][1])
            rows_b = order[c:c + r['batch']]
            loss = F.cross_entropy(model(x[rows_b]), y[rows_b], weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
            step += 1
        model.eval()
        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = F.cross_entropy(val_logits, val_y).item()
            val_auroc = auroc(val_y.numpy(), torch.softmax(val_logits, -1).numpy())
        rows.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_loss': val_loss,
                     'val_auroc': val_auroc, 'lr': lr})
        if val_loss < best:
            best, wait = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= r['patience']:
                break
    model.load_state_dict(best_state)
    save_atomic(best_state, ckpt)
    write_history(history, rows)
    print(f'  {name}: {len(rows)} epochs, best val loss {best:.4f}', flush=True)
    return model.eval()


def train(args, cohort, out, labels, device):
    ev = os.path.join(out, 'evaluation')
    budgets = sorted(args.budgets, reverse=True)
    todo = [k for k in args.folds if not os.path.exists(os.path.join(ev, 'predictions', f'fold_{k}_eagle.npz'))]
    print(f'train: folds {todo}, budgets {budgets}', flush=True)
    if not todo:
        return
    every = every_slide(cohort, todo, labels)
    missing = [s.slide_id for s in every if not os.path.exists(embeddings_path(out, s.slide_id))]
    if missing:
        raise SystemExit(f'{len(missing)} slides without embeddings, e.g. {missing[0]}')
    emb, n_tiles = {}, {}
    for s in every:
        with h5py.File(embeddings_path(out, s.slide_id), 'r') as f:
            have = [int(b) for b in f['embeddings'].attrs['budgets']]
            if not set(budgets) <= set(have):
                raise SystemExit(f'{s.slide_id}: embeddings of budgets {have}, not {budgets}')
            e = f['embeddings'][:]
            emb[s.slide_id] = {b: e[have.index(b)] for b in budgets}
            n_tiles[s.slide_id] = len(f['attention'])
    for k in todo:
        train_s, val_s, test_s = (fold_slides(cohort, k, [p], labels) for p in ('train', 'val', 'test'))
        probs = []
        for b in budgets:
            def xy(slides, b=b):
                return (torch.from_numpy(np.stack([emb[s.slide_id][b] for s in slides])),
                        torch.tensor([s.label for s in slides]))

            (x, y), (vx, vy), (tx, _) = xy(train_s), xy(val_s), xy(test_s)
            model = fit(x, y, vx, vy, cohort.n_classes, args.seed + k,
                        os.path.join(out, 'checkpoints', f'mlp_k{b}_fold_{k}.pt'),
                        os.path.join(out, 'history', f'mlp_k{b}_fold_{k}.csv'), f'k {b} fold {k}')
            with torch.no_grad():
                probs.append(torch.softmax(model(tx), -1).numpy())
        save_predictions(ev, k, 'eagle', np.stack(probs), test_s, budgets,
                         n_tiles=np.array([n_tiles[s.slide_id] for s in test_s]))
        table = write_metrics(ev, k, STRATEGIES)
        print(f'fold {k}: ' + ', '.join(f'k {r.k}: AUROC {r.auroc:.4f}' for r in table.itertuples()), flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m ixtli_experiments.competitors.eagle', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['select', 'train'])
    p.add_argument('--cohort', required=True, help='cohort file with the competitors block')
    p.add_argument('--chief', default=None, help='select: CHIEF checkpoint, CHIEF_pretraining.pth')
    p.add_argument('--folds', default='0-9', help='fold indices, e.g. 0,3 or 0-9')
    p.add_argument('--budgets', default=','.join(map(str, BUDGETS)), help='budgets K')
    p.add_argument('--shard', default='0/1', help='select: i/n, every n-th slide starting at i')
    p.add_argument('--seed', type=int, default=32, help='fold k uses seed + k')
    p.add_argument('--run', default='eagle')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--device', default=None)
    args = p.parse_args(argv)
    args.folds = parse_folds(args.folds)
    args.budgets = [int(b) for b in str(args.budgets).split(',')]
    cohort = config.load_cohort(args.cohort)
    out = config.run_dir(config.output_root(args.output_root), cohort, args.run)
    for d in ('checkpoints', 'history', 'embeddings'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'eagle', 'cohort': cohort.name, 'seed': args.seed, **RECIPE})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    {'select': select, 'train': train}[args.stage](args, cohort, out, read_labels(cohort), device)


if __name__ == '__main__':
    main()
