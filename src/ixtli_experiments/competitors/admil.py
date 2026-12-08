"""ADMIL, attention-distilled MIL, implemented from its paper and run on our cohorts.

ADMIL (Stothers et al., 2026) classifies a slide from the K tiles that a light image network
ranks highest from their pixels; only those tiles are encoded. It is trained in three steps,
each on its own, and the scores of the light network are computed in a fourth:

teacher
    A non-gated attention MIL (ABMIL) on the 20x features of every tile: attention logits
    ``w^T tanh(W z + b)`` with a hidden width of 512, softmax pooling and a task head with a
    hidden layer of 512. Its attention logits for every slide are kept for PriorNet, and its
    test predictions are the strategy ``admil_teacher``.
priornet
    PriorNet, an EfficientNet-B0 (ImageNet-1K weights) with a scalar output that scores each
    20x tile from its image, trained with ``KL(alpha || q) = sum_i alpha_i log((alpha_i + eps)
    / (q_i + eps))``, ``alpha`` the softmax of the teacher's attention logits and ``q`` the
    softmax of the scores. Each slide contributes a fixed sample of M tiles, the M/2 of
    highest teacher attention and M/2 drawn from the rest, with M a tenth of the mean number of
    tiles of a training slide; both distributions are taken over the sample. The checkpoint is
    the epoch of lowest validation KL.
score
    PriorNet scores every tile of every slide, once per fold.
student
    For each budget K, an ABMIL of the teacher's form trained on the features of the K tiles of
    highest PriorNet score of each slide. At inference PriorNet scores every tile, the K tiles
    of highest score are encoded and the student classifies them: the strategy ``admil``, one
    budget per K, at the budgets of the degradation curve.

The recipes are the paper's. ABMIL: AdamW with weight decay 1e-4, 40 epochs, one slide per
step, cosine decay of the learning rate, mixed precision, dropout 0.1, gradient norm clipped at
1.0, class-balanced cross-entropy, learning rate 1e-4 for the teacher and 1e-3 for the students,
the checkpoint of highest validation AUROC. PriorNet: AdamW with learning rate 1e-4 and weight
decay 1e-5, 20 epochs, one slide per step, cosine decay, mixed precision, dropout 0.2 before the
output layer, gradient norm clipped at 1.0.

Where the paper does not specify, the choices are: the ABMIL's dropout acts on the hidden
layers of the attention and of the head; the class-balanced cross-entropy of a slide of class c
is its cross-entropy times ``n / (C n_c)`` over the training slides; ``eps`` is 1e-8; the
sample of each slide is drawn once per fold with the fold's seed; the learning rates decay to
zero per step; PriorNet's images are the 20x tiles of the features, resized to 224 px and
stored as JPEG at quality 90 (``scripts/tile_jpegs.py``), normalised with ImageNet's mean and
standard deviation; a slide's sample passes through PriorNet in chunks of 128 tiles with
activation checkpointing, so batch normalisation normalises 128 tiles at a time (its running
statistics move once per slide, as with the slide's sample in one batch), the sample shuffled
at every step so that each chunk mixes the tiles of highest attention and the drawn ones as the
whole sample does. The tile encoder is the frozen encoder of every method of the comparison,
CONCH v1.5, in place of the paper's Virchow2.

Input
-----
The 20x features of the cohort and the ``tiles_20x`` JPEG files of the ``competitors`` block of
the cohort file, one tile per row of the feature file.

Outputs
-------
Under ``<output root>/<cohort>/<run>/`` (the run defaults to ``admil``): ``run.yaml``,
``checkpoints/`` (``teacher_fold_{k}.pt``, ``priornet_fold_{k}.pt``,
``student_k{K}_fold_{k}.pt``), ``history/``, ``teacher/fold_{k}.h5`` (attention logits and
logits per slide), ``scores/{slide_id}.h5`` (PriorNet's scores of every tile, ``fold_{k}``),
``fidelity.csv`` (Pearson and Spearman correlation of PriorNet's and the teacher's attention on
the test slides, the paper's agreement measure), and the test predictions in the evaluation
layout of the package under ``evaluation``. Every step skips what is written, and PriorNet
resumes from its last epoch.

References
----------
Stothers, D., Wu, R.-C., Lotter, W. ADMIL: attention-distilled multiple instance learning for
selective foundation model inference in pathology. arXiv:2608.22066, 2026.
Tan, M., Le, Q. V. EfficientNet: rethinking model scaling for convolutional neural networks.
ICML 2019.

Usage, with a cohort file that has the competitors block::

    python -m ixtli_experiments.competitors.admil teacher --cohort cohorts/tcga_brca_er/cohort.yaml
    python -m ixtli_experiments.competitors.admil priornet --cohort cohorts/tcga_brca_er/cohort.yaml --folds 0
    python -m ixtli_experiments.competitors.admil score --cohort cohorts/tcga_brca_er/cohort.yaml --shard 0/10
    python -m ixtli_experiments.competitors.admil student --cohort cohorts/tcga_brca_er/cohort.yaml
"""
import argparse
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ixtli import config
from ixtli_experiments.competitors.common import (load_bags, save_atomic, save_predictions, seed_all, write_history,
                                      write_metrics)
from ixtli.data.cohort import fold_slides, read_labels
from ixtli_experiments.evaluate.degradation import BUDGETS as DEGRADATION_BUDGETS
from ixtli.metrics import auroc
from ixtli.train.ixtli import parse_folds

RECIPE = {'hidden': 512, 'dropout': 0.1, 'epochs': 40, 'weight_decay': 1e-4, 'teacher_lr': 1e-4,
          'student_lr': 1e-3, 'clip': 1.0, 'prior_lr': 1e-4, 'prior_weight_decay': 1e-5,
          'prior_epochs': 20, 'prior_dropout': 0.2, 'sample_fraction': 0.10, 'eps': 1e-8,
          'chunk': 128}
TEACHER = 'admil_teacher'
STRATEGIES = [TEACHER, 'admil']
# The budgets of the degradation curve; K = 0 (every tile) is the teacher.
BUDGETS = tuple(b for b in DEGRADATION_BUDGETS if b > 0)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class ABMIL(nn.Module):
    """Non-gated attention MIL of ADMIL: attention ``w^T tanh(W z + b)``, softmax pooling and a
    head with one hidden layer.

    ``forward`` takes the features [N, D] of a bag and returns the logits [C] and the attention
    logits [N].
    """

    def __init__(self, dim, n_classes, hidden=512, dropout=0.1):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Dropout(dropout),
                                       nn.Linear(hidden, 1))
        self.head = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, n_classes))

    def forward(self, x):
        a = self.attention(x).squeeze(1).float()
        bag = torch.softmax(a, dim=0) @ x.float()
        return self.head(bag).float(), a


class PriorNet(nn.Module):
    """EfficientNet-B0 with a scalar output: one score per tile image.

    ``forward`` takes uint8 images [N, 3, H, W] and returns the scores [N]. The images are
    normalised and passed in chunks of at most ``chunk``, of equal sizes up to one; in training
    with gradients, each chunk is checkpointed, so the activations of one chunk are held at a
    time, and the running statistics of batch normalisation move per bag as with the bag passed
    whole.
    """

    def __init__(self, pretrained=True, dropout=0.2, chunk=128):
        super().__init__()
        from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

        self.net = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None,
                                   dropout=dropout)
        self.net.classifier[1] = nn.Linear(self.net.classifier[1].in_features, 1)
        self.chunk = chunk
        self.batch_norms = [m for m in self.net.modules() if isinstance(m, nn.BatchNorm2d)]
        self.bn_momentum = self.batch_norms[0].momentum
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def _scores(self, images):
        return self.net((images.float() / 255.0 - self.mean) / self.std).squeeze(1)

    def forward(self, images):
        parts = torch.tensor_split(images, -(-images.shape[0] // self.chunk))
        checkpointed = self.training and torch.is_grad_enabled()
        if self.training:
            # Batch normalisation updates its running statistics once per chunk, twice when the
            # chunk is checkpointed (forward and recomputation); the momentum is set so that a
            # bag moves them as one update at the network's momentum would, as a bag passed
            # whole does.
            updates = len(parts) * (2 if checkpointed else 1)
            for m in self.batch_norms:
                m.momentum = 1.0 - (1.0 - self.bn_momentum) ** (1.0 / updates)
        out = [checkpoint(self._scores, p, use_reentrant=False) if checkpointed else self._scores(p)
               for p in parts]
        return torch.cat(out).float()


def prior_loss(scores, attention_logits, eps=1e-8):
    """ADMIL's distillation loss ``sum_i alpha_i log((alpha_i + eps) / (q_i + eps))`` over one
    slide's tiles, with ``alpha`` and ``q`` the softmax of the teacher's attention logits and of
    PriorNet's scores."""
    alpha = torch.softmax(attention_logits.float(), dim=0)
    q = torch.softmax(scores.float(), dim=0)
    return (alpha * torch.log((alpha + eps) / (q + eps))).sum()


def training_sample(attention_logits, m, rng):
    """Rows of a slide's PriorNet sample, sorted: the ``m // 2`` tiles of highest teacher
    attention and ``m - m // 2`` drawn without replacement from the rest; every tile when the
    slide has at most ``m``."""
    n = len(attention_logits)
    if n <= m:
        return np.arange(n)
    order = np.argsort(-np.asarray(attention_logits), kind='stable')
    rest = rng.choice(order[m // 2:], m - m // 2, replace=False)
    return np.sort(np.concatenate([order[:m // 2], rest]))


def top_rows(scores, k):
    """Rows of the ``min(k, N)`` tiles of highest score, sorted."""
    k = min(k, len(scores))
    return np.sort(np.argpartition(-scores, k - 1)[:k]) if k < len(scores) else np.arange(len(scores))


def read_jpegs(path, rows=None):
    """JPEG bytes of the given tiles of a slide (every tile when ``rows`` is None), each a uint8
    tensor, from a file of ``scripts/tile_jpegs.py``. The file's bytes are read in one piece, many
    times faster on a network file system than one read per tile; the tiles of ``rows`` are
    copied out of it."""
    with h5py.File(path, 'r') as f:
        off = f['offsets'][:]
        blob = f['jpeg'][:]
    if rows is None:
        return [torch.from_numpy(blob[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
    return [torch.from_numpy(blob[off[i]:off[i + 1]].copy()) for i in rows]


def decode(jpegs, device):
    """uint8 images [N, 3, H, W] on ``device``, decoded there (nvJPEG on a GPU)."""
    from torchvision.io import decode_jpeg

    return torch.stack(decode_jpeg(jpegs, device=device))


def autocast(device):
    return torch.autocast('cuda', dtype=torch.float16, enabled=str(device).startswith('cuda'))


def predict(model, slides, bag_of, device):
    """Class probabilities [slides, classes] of a list of slides."""
    model.eval()
    out = []
    with torch.no_grad(), autocast(device):
        for s in slides:
            out.append(torch.softmax(model(bag_of(s).to(device).float())[0], -1).cpu().numpy())
    return np.stack(out)


def fit_abmil(model, bag_of, train, val, lr, seed, device, ckpt, history, name):
    """Train an ABMIL with ADMIL's recipe; the model is left at the epoch of highest validation
    AUROC, saved to ``ckpt``. Returns that AUROC."""
    n_classes = model.head[-1].out_features
    y = np.array([s.label for s in train])
    weight = torch.tensor(len(y) / (n_classes * np.maximum(np.bincount(y, minlength=n_classes), 1)),
                          dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=RECIPE['weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RECIPE['epochs'] * len(train))
    scaler = torch.amp.GradScaler('cuda', enabled=str(device).startswith('cuda'))
    rng = np.random.default_rng(seed)
    y_val = np.array([s.label for s in val])
    best, rows = -1.0, []
    for epoch in range(RECIPE['epochs']):
        t = time.time()
        model.train()
        total = 0.0
        for i in rng.permutation(len(train)):
            s = train[i]
            with autocast(device):
                logits, _ = model(bag_of(s).to(device).float())
            loss = weight[s.label] * F.cross_entropy(logits[None], torch.tensor([s.label], device=device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), RECIPE['clip'])
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        auc = float(auroc(y_val, predict(model, val, bag_of, device)))
        auc = -1.0 if np.isnan(auc) else auc
        rows.append({'epoch': epoch, 'train_loss': total / len(train), 'val_auroc': auc,
                     'seconds': round(time.time() - t, 1)})
        print(f'  {name} epoch {epoch}: loss {total / len(train):.4f}, val AUROC {auc:.4f}, '
              f'{time.time() - t:.0f} s', flush=True)
        if auc > best:
            best = auc
            save_atomic(model.state_dict(), ckpt)
    write_history(history, rows)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return best


def build_abmil(cohort):
    return ABMIL(cohort.feature_dim, cohort.n_classes, RECIPE['hidden'], RECIPE['dropout'])


def tiles_path(cohort, slide_id):
    return cohort.competitor_path('tiles_20x', slide_id)


def every_slide(cohort, folds, labels):
    """Slides of every partition of the given folds, sorted by id."""
    seen = {}
    for k in folds:
        for s in fold_slides(cohort, k, ['train', 'val', 'test'], labels):
            seen[s.slide_id] = s
    return [seen[s] for s in sorted(seen)]


def teacher(args, cohort, out, labels, device):
    ev = os.path.join(out, 'evaluation')
    todo = [k for k in args.folds
            if not os.path.exists(os.path.join(ev, 'predictions', f'fold_{k}_{TEACHER}.npz'))]
    print(f'teacher: folds {todo} to train', flush=True)
    if not todo:
        return
    every = every_slide(cohort, todo, labels)
    bags = load_bags({s.slide_id: s.features for s in every}, cohort.feature_key, '20x bags')
    bag_of = lambda s: bags[s.slide_id]  # noqa: E731
    for k in todo:
        seed_all(args.seed + k)
        train, val, test = (fold_slides(cohort, k, [p], labels) for p in ('train', 'val', 'test'))
        model = build_abmil(cohort).to(device)
        best = fit_abmil(model, bag_of, train, val, RECIPE['teacher_lr'], args.seed + k, device,
                         os.path.join(out, 'checkpoints', f'teacher_fold_{k}.pt'),
                         os.path.join(out, 'history', f'teacher_fold_{k}.csv'), f'teacher fold {k}')
        path = os.path.join(out, 'teacher', f'fold_{k}.h5')
        tmp = f'{path}.{os.getpid()}.part'
        with torch.no_grad(), autocast(device), h5py.File(tmp, 'w') as f:
            for s in train + val + test:
                logits, a = model(bags[s.slide_id].to(device).float())
                f.create_dataset(f'{s.slide_id}/attention', data=a.cpu().numpy().astype(np.float32))
                f.create_dataset(f'{s.slide_id}/logits', data=logits.cpu().numpy().astype(np.float32))
            f.attrs['val_auroc'] = best
        os.replace(tmp, path)
        save_predictions(ev, k, TEACHER, predict(model, test, bag_of, device)[None], test, [0],
                         n_tiles=np.array([len(bags[s.slide_id]) for s in test]))
        table = write_metrics(ev, k, STRATEGIES)
        print(f'teacher fold {k}: val AUROC {best:.4f}, test AUROC '
              f'{float(table.set_index("strategy").auroc[TEACHER]):.4f}', flush=True)


def priornet(args, cohort, out, labels, device):
    for k in args.folds:
        ckpt = os.path.join(out, 'checkpoints', f'priornet_fold_{k}.pt')
        history = os.path.join(out, 'history', f'priornet_fold_{k}.csv')
        if os.path.exists(ckpt) and os.path.exists(history):
            print(f'priornet fold {k}: trained, skipped', flush=True)
            continue
        train_priornet(args, cohort, out, labels, device, k, ckpt, history)


def train_priornet(args, cohort, out, labels, device, k, ckpt, history):
    seed_all(args.seed + k)
    train, val = (fold_slides(cohort, k, [p], labels) for p in ('train', 'val'))
    with h5py.File(os.path.join(out, 'teacher', f'fold_{k}.h5'), 'r') as f:
        att = {s.slide_id: f[f'{s.slide_id}/attention'][:] for s in train + val}
    m = int(round(RECIPE['sample_fraction'] * np.mean([len(att[s.slide_id]) for s in train])))
    rng = np.random.default_rng(args.seed + k)
    train = [s for s in train if len(att[s.slide_id]) > 1]
    rows = {s.slide_id: training_sample(att[s.slide_id], m, rng) for s in train + val}
    target = {sid: torch.from_numpy(att[sid][r]) for sid, r in rows.items()}
    t = time.time()
    jpegs = {}
    for i, s in enumerate(train + val):
        jpegs[s.slide_id] = read_jpegs(tiles_path(cohort, s.slide_id), rows[s.slide_id])
        if (i + 1) % 200 == 0:
            print(f'  fold {k}: tiles of {i + 1}/{len(train) + len(val)} slides read, {time.time() - t:.0f} s',
                  flush=True)
    size = sum(j.numel() for v in jpegs.values() for j in v) / 1e9
    print(f'priornet fold {k}: M = {m} tiles per slide, {len(train)} training and {len(val)} validation '
          f'slides, {size:.1f} GB of JPEG read in {time.time() - t:.0f} s', flush=True)

    model = PriorNet(dropout=RECIPE['prior_dropout'], chunk=RECIPE['chunk']).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE['prior_lr'], weight_decay=RECIPE['prior_weight_decay'])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RECIPE['prior_epochs'] * len(train))
    scaler = torch.amp.GradScaler('cuda', enabled=str(device).startswith('cuda'))
    last = f'{ckpt}.last'
    start, best, log = 0, float('inf'), []
    if os.path.exists(last):
        state = torch.load(last, map_location=device, weights_only=False)
        for obj, key in ((model, 'model'), (opt, 'opt'), (sched, 'sched'), (scaler, 'scaler')):
            obj.load_state_dict(state[key])
        start, best, log = state['epoch'] + 1, state['best'], state['log']
        print(f'priornet fold {k}: resumed after epoch {state["epoch"]}', flush=True)

    def kl_of(s, order=None):
        tiles, t = jpegs[s.slide_id], target[s.slide_id]
        if order is not None:
            tiles, t = [tiles[j] for j in order], t[torch.from_numpy(order)]
        with autocast(device):
            scores = model(decode(tiles, device))
        return prior_loss(scores, t.to(device), RECIPE['eps'])

    for epoch in range(start, RECIPE['prior_epochs']):
        t = time.time()
        model.train()
        total = 0.0
        rng = np.random.default_rng([args.seed + k, epoch])
        for i in rng.permutation(len(train)):
            loss = kl_of(train[i], rng.permutation(len(target[train[i].slide_id])))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), RECIPE['clip'])
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            val_kl = float(np.mean([kl_of(s).item() for s in val]))
        log.append({'epoch': epoch, 'train_kl': total / len(train), 'val_kl': val_kl,
                    'seconds': round(time.time() - t, 1)})
        print(f'  priornet fold {k} epoch {epoch}: KL {total / len(train):.4f}, val KL {val_kl:.4f}, '
              f'{time.time() - t:.0f} s', flush=True)
        if val_kl < best:
            best = val_kl
            save_atomic(model.state_dict(), ckpt)
        save_atomic({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                     'scaler': scaler.state_dict(), 'epoch': epoch, 'best': best, 'log': log}, last)
    write_history(history, log)
    os.remove(last)
    if str(device).startswith('cuda'):
        print(f'priornet fold {k}: peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB', flush=True)


def score_path(out, slide_id):
    return os.path.join(out, 'scores', f'{slide_id}.h5')


def score(args, cohort, out, labels, device):
    models = {}
    for k in args.folds:
        if not os.path.exists(os.path.join(out, 'history', f'priornet_fold_{k}.csv')):
            raise SystemExit(f'priornet fold {k} is not trained')
        model = PriorNet(pretrained=False, chunk=args.batch).to(device)
        model.load_state_dict(torch.load(os.path.join(out, 'checkpoints', f'priornet_fold_{k}.pt'),
                                         map_location=device, weights_only=True))
        models[k] = model.eval()
    i, n = (int(v) for v in args.shard.split('/'))
    slides = every_slide(cohort, args.folds, labels)[i::n]
    keys = [f'fold_{k}' for k in args.folds]
    t0, tiles = time.time(), 0
    for j, s in enumerate(slides):
        path = score_path(out, s.slide_id)
        old = {}
        if os.path.exists(path):
            with h5py.File(path, 'r') as f:
                old = {key: f[key][:] for key in f}
            if all(key in old for key in keys):
                continue
        jpegs = read_jpegs(tiles_path(cohort, s.slide_id))
        with h5py.File(s.features, 'r') as f:
            if f[cohort.feature_key].shape[0] != len(jpegs):
                raise SystemExit(f'{s.slide_id}: {f[cohort.feature_key].shape[0]} features and {len(jpegs)} tiles')
        out_scores = {key: [] for key in keys}
        with torch.no_grad(), autocast(device):
            for c in range(0, len(jpegs), args.batch):
                images = decode(jpegs[c:c + args.batch], device)
                for k, model in models.items():
                    out_scores[f'fold_{k}'].append(model(images).cpu().numpy())
        tmp = f'{path}.{os.getpid()}.part'
        with h5py.File(tmp, 'w') as f:
            for key, v in {**old, **{key: np.concatenate(v) for key, v in out_scores.items()}}.items():
                f.create_dataset(key, data=np.asarray(v, dtype=np.float32))
        os.replace(tmp, path)
        tiles += len(jpegs)
        print(f'  {j + 1}/{len(slides)} {s.slide_id}: {len(jpegs)} tiles, '
              f'{tiles / (time.time() - t0):.0f} tiles/s so far', flush=True)
    done = sum(os.path.exists(score_path(out, s.slide_id)) for s in slides)
    print(f'shard {i}/{n}: {done} of {len(slides)} slides scored', flush=True)


def correlations(a, b):
    """Pearson and Spearman correlation of two score vectors."""
    rank = lambda v: np.argsort(np.argsort(v, kind='stable'), kind='stable').astype(float)  # noqa: E731
    return float(np.corrcoef(a, b)[0, 1]), float(np.corrcoef(rank(a), rank(b))[0, 1])


def student(args, cohort, out, labels, device):
    ev = os.path.join(out, 'evaluation')
    budgets = sorted(args.budgets, reverse=True)
    todo = [k for k in args.folds if not os.path.exists(os.path.join(ev, 'predictions', f'fold_{k}_admil.npz'))]
    print(f'students: folds {todo} to train, budgets {budgets}', flush=True)
    if not todo:
        return
    every = every_slide(cohort, todo, labels)
    missing = [s.slide_id for s in every if not os.path.exists(score_path(out, s.slide_id))]
    if missing:
        raise SystemExit(f'{len(missing)} slides without PriorNet scores, e.g. {missing[0]}')
    bags = load_bags({s.slide_id: s.features for s in every}, cohort.feature_key, '20x bags')
    fidelity_path = os.path.join(out, 'fidelity.csv')
    fidelity = []
    for k in todo:
        seed_all(args.seed + k)
        scores = {}
        for s in every:
            with h5py.File(score_path(out, s.slide_id), 'r') as f:
                scores[s.slide_id] = f[f'fold_{k}'][:]
        train, val, test = (fold_slides(cohort, k, [p], labels) for p in ('train', 'val', 'test'))
        probs = []
        for b in budgets:
            rows = {s.slide_id: torch.from_numpy(top_rows(scores[s.slide_id], b)) for s in train + val + test}

            def bag_of(s, rows=rows):
                return bags[s.slide_id][rows[s.slide_id]]

            model = build_abmil(cohort).to(device)
            best = fit_abmil(model, bag_of, train, val, RECIPE['student_lr'], args.seed + k, device,
                             os.path.join(out, 'checkpoints', f'student_k{b}_fold_{k}.pt'),
                             os.path.join(out, 'history', f'student_k{b}_fold_{k}.csv'), f'student k {b} fold {k}')
            probs.append(predict(model, test, bag_of, device))
            print(f'student k {b} fold {k}: val AUROC {best:.4f}', flush=True)
        save_predictions(ev, k, 'admil', np.stack(probs), test, budgets,
                         n_tiles=np.array([len(scores[s.slide_id]) for s in test]))
        table = write_metrics(ev, k, STRATEGIES)
        print(f'fold {k}: ' + ', '.join(f'{r.strategy} k {r.k}: AUROC {r.auroc:.4f}' for r in table.itertuples()),
              flush=True)
        with h5py.File(os.path.join(out, 'teacher', f'fold_{k}.h5'), 'r') as f:
            pairs = [correlations(scores[s.slide_id], f[f'{s.slide_id}/attention'][:])
                     for s in test if len(scores[s.slide_id]) > 1]
        fidelity.append({'fold': k, 'slides': len(pairs), 'pearson': float(np.nanmean([p for p, _ in pairs])),
                         'spearman': float(np.nanmean([r for _, r in pairs]))})
        print(f'fold {k}: PriorNet against the teacher on the test slides, Pearson '
              f'{fidelity[-1]["pearson"]:.3f}, Spearman {fidelity[-1]["spearman"]:.3f}', flush=True)
    if os.path.exists(fidelity_path):
        import pandas as pd

        old = pd.read_csv(fidelity_path)
        fidelity = old[~old.fold.isin([r['fold'] for r in fidelity])].to_dict('records') + fidelity
    write_history(fidelity_path, sorted(fidelity, key=lambda r: r['fold']))


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m ixtli_experiments.competitors.admil', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['teacher', 'priornet', 'score', 'student'])
    p.add_argument('--cohort', required=True, help='cohort file with the competitors block')
    p.add_argument('--folds', default='0-9', help='fold indices, e.g. 0,3 or 0-9')
    p.add_argument('--budgets', default=','.join(map(str, BUDGETS)), help='budgets K of the students')
    p.add_argument('--shard', default='0/1', help='score: i/n, every n-th slide starting at i')
    p.add_argument('--batch', type=int, default=512, help='score: tiles decoded and scored at once')
    p.add_argument('--seed', type=int, default=32, help='fold k uses seed + k')
    p.add_argument('--run', default='admil')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--device', default=None)
    args = p.parse_args(argv)
    args.folds = parse_folds(args.folds)
    args.budgets = [int(b) for b in str(args.budgets).split(',')]
    cohort = config.load_cohort(args.cohort)
    out = config.run_dir(config.output_root(args.output_root), cohort, args.run)
    for d in ('checkpoints', 'history', 'teacher', 'scores'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'admil', 'cohort': cohort.name, 'seed': args.seed, **RECIPE})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    stages = {'teacher': teacher, 'priornet': priornet, 'score': score, 'student': student}
    stages[args.stage](args, cohort, out, read_labels(cohort), device)


if __name__ == '__main__':
    main()
