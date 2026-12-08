"""HDMIL, hierarchical distillation MIL, trained and evaluated on our cohorts.

HDMIL (Dong et al., 2025) classifies a slide from the 20x tiles a light network keeps after
looking at a low-resolution view of each tile. It is trained in two stages:

DMIN
    A CLAM-MB (Lu et al., 2021) on the 20x features, with one gated attention branch per
    class, whose bag and instance classifiers are Chebyshev KAN layers (``ChebyKANLayer``) and
    whose instance loss is the smooth top-1 SVM. In training, a hard Gumbel-sigmoid of each
    class's attention logits (temperature 0.7, threshold 0.5, straight-through gradient)
    gives a keep mask; the attention is re-normalised on the kept tiles and the kept bag is
    classified too. The loss is ``0.7 CE(bag) + 0.3 L_inst + 0.5 KL(select || bag)
    + 0.5 MSE(M_select, M) + 2 MSE(keep rate, r)``, with ``r`` the target keep rate
    (``mask_ratio``). At inference each class pools the tiles whose sigmoid attention passes
    the threshold.
LIPN
    A MobileNetV4-conv-tiny on the 16 x 16 view at 1.25x of every 20x tile, giving one logit
    per class and tile; its hard sigmoid masks are distilled from DMIN's masks with an L1 loss
    plus the squared difference of the keep rates, DMIN frozen. At inference LIPN's masks
    choose the tiles whose 20x features are extracted, and DMIN classifies them.

Input
-----
The 20x features of the cohort and the 1.25x images of the ``competitors`` block of the
cohort file (``images_1.25x``: ``images`` [N, 16, 16, 3] uint8, one per 20x tile in the
order of the feature file). The per-cohort settings of the method (``hdmil`` in the same
block) override the defaults below: ``mask_ratio`` 0.7 for TCGA-BRCA and 0.6 for CAMELYON16
and TCGA-RCC in the released configurations, ``subtyping`` and ``k_sample`` (8 for TCGA-RCC)
as for CLAM.

Recipes (the released configurations): DMIN with Adam, lr 3e-4, weight decay 1e-5, KAN
degree 12 with Xavier initialisation, ``k_sample`` 32, one slide per step drawn by the
class-balanced sampler with replacement, up to 200 epochs, the checkpoint at the lowest
validation loss from epoch 50 on and early stopping with patience 20 from then; LIPN with
Adam, lr 1e-4, weight decay 1e-5, up to 200 epochs, the checkpoint at the lowest validation
loss of DMIN fed with LIPN's masks, patience 5. Fold k is seeded with ``seed + k`` before
each stage.

Differences from the released code: the folds are read from our split files by slide id and
the labels from our label table; ``np.Inf`` and the ``topk`` package are replaced
(``ixtli_experiments.vendored.smooth_topk``); the keep rate is the union of the masks over every class
(the released code adds classes 0 and 1); ``log_softmax`` has an explicit axis. Two
behaviours of the released code are kept: the kept bag's attention is normalised over tiles
and classes together in training (per class at inference), and DMIN stays in training mode
while LIPN is distilled from it, so its dropout is active.

Outputs
-------
Under ``<output root>/<cohort>/<run>/`` (the run defaults to ``hdmil``): ``run.yaml``,
``checkpoints/dmin_fold_{k}.pt`` and ``checkpoints/lipn_fold_{k}.pt``,
``history_dmin_fold_{k}.csv`` and ``history_lipn_fold_{k}.csv``. A stage whose checkpoint and
history both exist is skipped. The evaluation writes, under ``<run>/evaluation``, two
strategies in the layout of ``ixtli_experiments.evaluate.degradation``, both deterministic:

``hdmil_threshold``
    The method: LIPN's masks at its threshold, one per class, and DMIN's prediction from the
    kept tiles. The budget ``k`` of the metrics row is the mean number of tiles kept (the
    union over classes), rounded; the predictions file stores per slide the tiles kept
    (``kept``, ``kept_per_class``) and the tiles of the slide (``n_tiles``).
``hdmil_topk``
    A modification of the method, for the degradation curve: the ``k`` tiles of highest
    LIPN score (the largest sigmoid over the classes) are kept for every class, at each
    budget of ``--budgets`` (0 keeps every tile).

References
----------
Dong, J. et al. Fast and accurate gigapixel pathological image classification with
hierarchical distillation multi-instance learning. CVPR 2025.
Lu, M. Y. et al. Data-efficient and weakly supervised computational pathology on whole-slide
images. Nature Biomedical Engineering 5, 555-570, 2021.
Qin, D. et al. MobileNetV4: universal models for the mobile ecosystem. ECCV 2024.

Usage::

    python -m ixtli_experiments.competitors.hdmil train --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --folds 0-9 --seed 32 --output-root /path/to/outputs
    python -m ixtli_experiments.competitors.hdmil evaluate --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --run hdmil --folds 0-9 --output-root /path/to/outputs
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
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from ixtli import config
from ixtli_experiments.competitors.common import (balanced_sampler, peak_memory, save_predictions, seed_all,
                                      write_history, write_metrics)
from ixtli.data.cohort import fold_slides, read_labels
from ixtli_experiments.evaluate.degradation import BUDGETS, read_run, resolve_run
from ixtli.metrics import auroc
from ixtli.models.mil import GatedAttention
from ixtli.train.ixtli import parse_folds
from ixtli_experiments.vendored.smooth_topk import SmoothTop1SVM

STRATEGIES = ('hdmil_threshold', 'hdmil_topk')
RECIPE = {'degree': 12, 'k_sample': 32, 'subtyping': False, 'mask_ratio': 0.6, 'tau': 0.7,
          'threshold': 0.5, 'dropout': 0.25, 'hidden': 512, 'attention_hidden': 256,
          'dmin_lr': 3e-4, 'dmin_weight_decay': 1e-5, 'dmin_epochs': 200, 'dmin_patience': 20,
          'dmin_stop_epoch': 50, 'lipn_lr': 1e-4, 'lipn_weight_decay': 1e-5, 'lipn_epochs': 200,
          'lipn_patience': 5}
# Weights of the terms of DMIN's loss: bag cross-entropy, instance loss, KL between the kept
# bag's and the whole bag's predictions, distance between their representations, keep rate.
LOSS_WEIGHTS = {'bag': 0.7, 'instance': 0.3, 'kl': 0.5, 'distance': 0.5, 'rate': 2.0}


def gumbel_sigmoid(logits, tau, threshold, hard=True):
    """Hard Gumbel-sigmoid with a straight-through gradient; the plain sigmoid without noise
    when ``hard`` is False (the inference rule)."""
    if not hard:
        return (torch.sigmoid(logits) > threshold).to(logits.dtype)
    g1 = -torch.empty_like(logits).exponential_().log()
    g2 = -torch.empty_like(logits).exponential_().log()
    soft = torch.sigmoid((logits + g1 - g2) / tau)
    return (soft > threshold).to(logits.dtype) - soft.detach() + soft


def straight_through_mask(logits, threshold):
    """Sigmoid thresholded to 0/1 with the sigmoid's gradient (LIPN's masks in training)."""
    soft = torch.sigmoid(logits)
    return (soft > threshold).to(logits.dtype) - soft.detach() + soft


def union_rate(masks):
    """Fraction of the tiles kept by any class, with the gradient of the sum of the masks."""
    total = masks.sum(dim=1)
    union = (total != 0).to(masks.dtype)
    return (union - total.detach() + total).sum() / masks.shape[0]


class ChebyKANLayer(nn.Module):
    """Kolmogorov-Arnold layer on Chebyshev polynomials: each output is a sum over the inputs
    of polynomials of degree ``degree`` in ``tanh(x)``, with Xavier-initialised coefficients."""

    def __init__(self, in_dim, out_dim, degree):
        super().__init__()
        self.degree = degree
        self.coefficients = nn.Parameter(torch.empty(in_dim, out_dim, degree + 1))
        nn.init.xavier_normal_(self.coefficients)

    def forward(self, x):
        x = torch.tanh(x)
        terms = [torch.ones_like(x), x]
        for _ in range(2, self.degree + 1):
            terms.append(2 * x * terms[-1] - terms[-2])
        cheby = torch.stack(terms[:self.degree + 1], dim=-1)                   # [..., in, degree + 1]
        return torch.einsum('...id,iod->...o', cheby, self.coefficients)


class DMIN(nn.Module):
    """DMIN: CLAM-MB with Chebyshev KAN classifiers and the Gumbel-sigmoid keep masks.

    Parameters
    ----------
    in_dim, n_classes : int
    hidden, attention_hidden : int
        Widths of the projected features and of the attention's hidden layer.
    dropout : float
        Dropout after the projection and inside the attention.
    degree : int
        Degree of the KAN classifiers.
    k_sample : int
        Tiles of highest and of lowest attention per instance step.
    subtyping : bool
        Also label the top tiles of every other class's branch negative for that class.
    tau, threshold : float
        Temperature of the Gumbel-sigmoid and the threshold of the masks.
    """

    def __init__(self, in_dim, n_classes, hidden=512, attention_hidden=256, dropout=0.25, degree=12,
                 k_sample=32, subtyping=False, tau=0.7, threshold=0.5):
        super().__init__()
        self.n_classes, self.k_sample, self.subtyping = n_classes, k_sample, subtyping
        self.tau, self.threshold = tau, threshold
        self.project = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden, attention_hidden, dropout, n_out=n_classes)
        self.bag_classifiers = nn.ModuleList([ChebyKANLayer(hidden, 1, degree) for _ in range(n_classes)])
        self.instance_classifiers = nn.ModuleList([ChebyKANLayer(hidden, 2, degree) for _ in range(n_classes)])
        self.instance_loss_fn = SmoothTop1SVM(n_classes=2)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def _apply(self, fn, *args, **kwargs):
        # The smooth top-1 SVM binds its label buffer when its losses are built; rebuild them
        # once the buffer has moved with the module.
        out = super()._apply(fn, *args, **kwargs)
        self.instance_loss_fn.get_losses()
        return out

    def attend(self, x):
        """Attention logits [N, classes] and projected features [N, hidden] of every tile."""
        h = self.project(x)
        return self.attention(h).reshape(h.shape[0], self.n_classes), h

    def classify(self, M):
        """Class logits [1, classes] of the per-class bag representations M [classes, hidden]."""
        return torch.cat([clf(M[c:c + 1]) for c, clf in enumerate(self.bag_classifiers)], dim=1)

    def pool(self, A, h, masks=None):
        """Class logits of the bag; with ``masks`` [N, classes], each class pools the tiles
        its mask keeps (a class keeping no tile pools the zero vector)."""
        if masks is None:
            return self.classify(torch.softmax(A, dim=0).T @ h)
        e = torch.exp(A - A.max(dim=0, keepdim=True).values) * masks
        alpha = e / (e.sum(dim=0, keepdim=True) + 1e-16)
        return self.classify(alpha.T @ h)

    def masks(self, A):
        """Keep masks [N, classes] at inference: the sigmoid of the logits above the threshold."""
        return gumbel_sigmoid(A, self.tau, self.threshold, hard=False)

    def instance_loss(self, A, h, label):
        """CLAM's instance loss, each class read on its own attention branch."""
        k = min(self.k_sample, h.shape[0])
        total = h.new_zeros(())
        for c, clf in enumerate(self.instance_classifiers):
            top = torch.topk(A[:, c], k).indices
            if c == label:
                bottom = torch.topk(-A[:, c], k).indices
                x = torch.cat([h[top], h[bottom]])
                y = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(h.device)
            elif self.subtyping:
                x, y = h[top], torch.zeros(k, dtype=torch.long, device=h.device)
            else:
                continue
            total = total + self.instance_loss_fn(clf(x), y)
        return total / self.n_classes if self.subtyping else total

    def training_loss(self, x, y, mask_ratio):
        """DMIN's loss of one bag and its terms; ``y`` is the label tensor [1]."""
        A, h = self.attend(x)
        M = torch.softmax(A, dim=0).T @ h                                             # [C, hidden]
        logits = self.classify(M)
        masks = gumbel_sigmoid(A, self.tau, self.threshold)                           # [N, C]
        keep_rate = union_rate(masks)
        e = torch.exp(A - A.max().detach()) * masks
        select_M = (e / e.sum()).T @ h          # normalised over tiles and classes, as released
        select_logits = self.classify(select_M)
        parts = {'bag': F.cross_entropy(logits, y),
                 'instance': self.instance_loss(A, h, int(y)),
                 'kl': F.kl_div(F.log_softmax(select_logits, dim=1), F.log_softmax(logits, dim=1),
                                reduction='batchmean', log_target=True),
                 'distance': F.mse_loss(select_M, M),
                 'rate': F.mse_loss(keep_rate, keep_rate.new_tensor(mask_ratio))}
        loss = sum(LOSS_WEIGHTS[k] * v for k, v in parts.items())
        return loss, logits, {**{k: v.item() for k, v in parts.items()}, 'keep_rate': keep_rate.item()}


def make_divisible(value, divisor=8):
    new = max(divisor, int(value + divisor / 2) // divisor * divisor)
    return new + divisor if new < 0.9 * value else new


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, kernel, stride=1):
        super().__init__(nn.Conv2d(cin, cout, kernel, stride, (kernel - 1) // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UniversalInvertedBottleneck(nn.Module):
    """MobileNetV4's block: optional depthwise convolution, 1 x 1 expansion, depthwise
    convolution with the stride, 1 x 1 projection, and a residual when the shape is kept."""

    def __init__(self, cin, cout, expand, start_kernel, middle_kernel, stride):
        super().__init__()
        layers = []
        if start_kernel:
            layers += [nn.Conv2d(cin, cin, start_kernel, 1, (start_kernel - 1) // 2, groups=cin, bias=False),
                       nn.BatchNorm2d(cin)]
        mid = make_divisible(cin * expand)
        layers += [nn.Conv2d(cin, mid, 1, bias=False), nn.BatchNorm2d(mid), nn.ReLU(inplace=True)]
        if middle_kernel:
            layers += [nn.Conv2d(mid, mid, middle_kernel, stride, (middle_kernel - 1) // 2, groups=mid, bias=False),
                       nn.BatchNorm2d(mid), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(mid, cout, 1, bias=False), nn.BatchNorm2d(cout)]
        self.block = nn.Sequential(*layers)
        self.identity = stride == 1 and cin == cout

    def forward(self, x):
        out = self.block(x)
        return out + x if self.identity else out


# MobileNetV4-conv-tiny of HDMIL: (kind, kernel, stride, channels) convolutions and
# (kind, start kernel, middle kernel, stride, channels, expansion) bottlenecks.
TINY_BLOCKS = [('conv', 3, 2, 16), ('conv', 3, 2, 16), ('conv', 1, 1, 16), ('conv', 3, 2, 48),
               ('conv', 1, 1, 24), ('uib', 5, 5, 2, 48, 2.0), ('uib', 3, 3, 2, 64, 2.0)]


class LIPN(nn.Module):
    """LIPN: MobileNetV4-conv-tiny on the 1.25x view of each tile, one logit per class.

    The input images are uint8 [N, 16, 16, 3], scaled to [-0.5, 0.5]; five strided stages
    reduce 16 px to 1 px, then a 1 x 1 convolution to 64 channels and a linear layer.
    """

    def __init__(self, n_classes, hidden=64):
        super().__init__()
        layers, c = [], 3
        for kind, *cfg in TINY_BLOCKS:
            if kind == 'conv':
                k, s, f = cfg
                layers.append(ConvBN(c, f, k, s))
            else:
                k0, k1, s, f, e = cfg
                layers.append(UniversalInvertedBottleneck(c, f, e, k0, k1, s))
            c = f
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.conv = ConvBN(c, hidden, 1)
        self.classifier = nn.Linear(hidden, n_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0, math.sqrt(2.0 / (m.kernel_size[0] * m.kernel_size[1] * m.out_channels)))
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, images):
        x = images.permute(0, 3, 1, 2).float() / 255.0 - 0.5
        x = self.conv(self.pool(self.features(x)))
        return self.classifier(x.flatten(1))


class DualBags(Dataset):
    """20x feature bags, optionally with the 1.25x images, and labels of a list of slides."""

    def __init__(self, cohort, slides, with_images):
        self.cohort, self.slides, self.with_images = cohort, slides, with_images

    def __len__(self):
        return len(self.slides)

    def __getitem__(self, i):
        s = self.slides[i]
        with h5py.File(s.features, 'r') as f:
            x = torch.from_numpy(f[self.cohort.feature_key][:])
        if not self.with_images:
            return x, s.label
        with h5py.File(self.cohort.competitor_path('images_1.25x', s.slide_id), 'r') as f:
            images = torch.from_numpy(f['images'][:])
        if images.shape[0] != x.shape[0]:
            raise ValueError(f'{s.slide_id}: {x.shape[0]} features and {images.shape[0]} 1.25x images')
        return x, images, s.label


def loaders_of(cohort, fold, labels, args, with_images):
    train, val = (fold_slides(cohort, fold, [p], labels) for p in ('train', 'val'))
    gen = torch.Generator().manual_seed(args.seed + fold) if args.seed is not None else None
    sampler = balanced_sampler([s.label for s in train], gen)
    print(f'  fold {fold}: {len(train)} training and {len(val)} validation slides', flush=True)
    return (DataLoader(DualBags(cohort, train, with_images), batch_size=1, sampler=sampler,
                       num_workers=args.workers),
            DataLoader(DualBags(cohort, val, with_images), batch_size=1, shuffle=False,
                       num_workers=args.workers))


def build_dmin(cohort, recipe):
    return DMIN(cohort.feature_dim, cohort.n_classes, hidden=recipe['hidden'],
                attention_hidden=recipe['attention_hidden'], dropout=recipe['dropout'],
                degree=recipe['degree'], k_sample=recipe['k_sample'], subtyping=recipe['subtyping'],
                tau=recipe['tau'], threshold=recipe['threshold'])


def validate(dmin, loader, device, lipn=None):
    """Validation loss and AUROC of DMIN, with its own masks or with LIPN's."""
    dmin.eval()
    if lipn is not None:
        lipn.eval()
    total, ys, ps = 0.0, [], []
    with torch.no_grad():
        for batch in tqdm(loader, leave=False, desc='val'):
            x, y = batch[0][0].to(device).float(), batch[-1].to(device)
            A, h = dmin.attend(x)
            masks = dmin.masks(A) if lipn is None else dmin.masks(lipn(batch[1][0].to(device)))
            logits = dmin.pool(A, h, masks)
            total += F.cross_entropy(logits, y).item()
            ps.append(torch.softmax(logits, 1)[0].cpu().numpy())
            ys.append(int(y))
    return total / max(1, len(ys)), auroc(ys, ps)


def fit(step, validate_epoch, epochs, patience, stop_epoch, ckpt, state, history_path, fold, name):
    """The epoch loop shared by the two stages.

    ``step(epoch)`` trains one epoch and returns a dict of training values;
    ``validate_epoch()`` returns the validation loss and AUROC. From ``stop_epoch`` on (epochs
    count from 1), an epoch that lowers the validation loss saves ``state()`` to ``ckpt``,
    and ``patience`` epochs without improvement stop the training, as in HDMIL's trainers.
    """
    history, best, bad = [], float('inf'), 0
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tr = step(ep)
        va_loss, va_auc = validate_epoch()
        history.append({'epoch': ep, **tr, 'val_loss': va_loss, 'val_auroc': va_auc,
                        'seconds': round(time.time() - t0, 1)})
        print(f'  fold {fold} {name} ep {ep}: ' + ', '.join(f'{k} {v:.4f}' for k, v in tr.items())
              + f'  val {va_loss:.4f} (AUROC {va_auc:.4f})  {history[-1]["seconds"]:.0f} s', flush=True)
        if ep < stop_epoch:
            continue
        if va_loss < best:
            best, bad = va_loss, 0
            torch.save(state(), ckpt)
        else:
            bad += 1
            if bad >= patience:
                break
    if not os.path.exists(ckpt):
        raise SystemExit(f'fold {fold} {name}: no epoch reached stop_epoch {stop_epoch}; nothing saved')
    write_history(history_path, history)


def train_dmin(cohort, recipe, fold, args, out, labels, device):
    if args.seed is not None:
        seed_all(args.seed + fold)
    loaders = loaders_of(cohort, fold, labels, args, with_images=False)
    dmin = build_dmin(cohort, recipe).to(device)
    opt = torch.optim.Adam(dmin.parameters(), lr=recipe['dmin_lr'], weight_decay=recipe['dmin_weight_decay'])

    def step(ep):
        dmin.train()
        totals, n, skipped = {}, 0, 0
        for x, y in tqdm(loaders[0], leave=False, desc='train'):
            x, y = x[0].to(device).float(), y.to(device)
            opt.zero_grad()
            loss, _, parts = dmin.training_loss(x, y, recipe['mask_ratio'])
            if torch.isnan(loss):
                skipped += 1
                continue
            loss.backward()
            opt.step()
            n += 1
            for k, v in {'train_loss': loss.item(), **parts}.items():
                totals[k] = totals.get(k, 0.0) + v
        return {**{k: v / max(1, n) for k, v in totals.items()}, 'skipped': skipped}

    ckpt = os.path.join(out, 'checkpoints', f'dmin_fold_{fold}.pt')
    fit(step, lambda: validate(dmin, loaders[1], device), recipe['dmin_epochs'], recipe['dmin_patience'],
        recipe['dmin_stop_epoch'], ckpt, dmin.state_dict, os.path.join(out, f'history_dmin_fold_{fold}.csv'),
        fold, 'dmin')
    mem = peak_memory(device)
    print(f'fold {fold} -> {ckpt}' + (f'  (peak GPU memory {mem:.2f} GB)' if mem else ''), flush=True)


def train_lipn(cohort, recipe, fold, args, out, labels, device):
    if args.seed is not None:
        seed_all(args.seed + fold)
    loaders = loaders_of(cohort, fold, labels, args, with_images=True)
    dmin = build_dmin(cohort, recipe).to(device)
    dmin.load_state_dict(torch.load(os.path.join(out, 'checkpoints', f'dmin_fold_{fold}.pt'),
                                    map_location='cpu', weights_only=True))
    for p in dmin.parameters():
        p.requires_grad_(False)
    lipn = LIPN(cohort.n_classes).to(device)
    opt = torch.optim.Adam(lipn.parameters(), lr=recipe['lipn_lr'], weight_decay=recipe['lipn_weight_decay'])

    def step(ep):
        dmin.train()                       # as released: the teacher's dropout stays active
        lipn.train()
        totals, n, skipped = {'train_loss': 0.0, 'keep_rate_dmin': 0.0, 'keep_rate_lipn': 0.0}, 0, 0
        for x, images, y in tqdm(loaders[0], leave=False, desc='train'):
            x, images = x[0].to(device).float(), images[0].to(device)
            with torch.no_grad():
                target = dmin.masks(dmin.attend(x)[0])
                target_rate = (target.sum(dim=1) != 0).float().mean()
            scores = straight_through_mask(lipn(images), recipe['threshold'])
            rate = union_rate(scores)
            loss = F.l1_loss(scores, target) + F.mse_loss(rate, target_rate)
            if torch.isnan(loss):
                skipped += 1
                continue
            opt.zero_grad()
            loss.backward()
            opt.step()
            n += 1
            totals['train_loss'] += loss.item()
            totals['keep_rate_dmin'] += target_rate.item()
            totals['keep_rate_lipn'] += rate.item()
        return {**{k: v / max(1, n) for k, v in totals.items()}, 'skipped': skipped}

    ckpt = os.path.join(out, 'checkpoints', f'lipn_fold_{fold}.pt')
    fit(step, lambda: validate(dmin, loaders[1], device, lipn), recipe['lipn_epochs'], recipe['lipn_patience'],
        1, ckpt, lipn.state_dict, os.path.join(out, f'history_lipn_fold_{fold}.csv'), fold, 'lipn')
    mem = peak_memory(device)
    print(f'fold {fold} -> {ckpt}' + (f'  (peak GPU memory {mem:.2f} GB)' if mem else ''), flush=True)


def recipe_of(cohort, args):
    recipe = {**RECIPE, **cohort.competitor_settings('hdmil')}
    unknown = set(recipe) - set(RECIPE)
    if unknown:
        raise SystemExit(f'{cohort.name}: unknown hdmil keys {sorted(unknown)}')
    for key in ('mask_ratio', 'dmin_epochs', 'dmin_stop_epoch', 'lipn_epochs'):
        value = getattr(args, key, None)
        if value is not None:
            recipe[key] = value
    return recipe


def train(args):
    cohort = config.load_cohort(args.cohort)
    recipe = recipe_of(cohort, args)
    root = config.output_root(args.output_root)
    out = config.run_dir(root, cohort, args.run)
    os.makedirs(os.path.join(out, 'checkpoints'), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'hdmil', 'cohort': cohort.name, 'seed': args.seed, **recipe})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'hdmil on {cohort.name}: {recipe} -> {out}', flush=True)
    labels = read_labels(cohort)
    stages = {'dmin': train_dmin, 'lipn': train_lipn}
    for fold in parse_folds(args.folds):
        for name, trainer in stages.items():
            if args.stage not in ('both', name):
                continue
            done = (os.path.join(out, 'checkpoints', f'{name}_fold_{fold}.pt'),
                    os.path.join(out, f'history_{name}_fold_{fold}.csv'))
            if all(os.path.exists(d) for d in done):
                print(f'fold {fold}: {name} trained, skipped')
                continue
            trainer(cohort, recipe, fold, args, out, labels, device)


def evaluate_fold(cohort, run, fold, args, out, labels, device, budgets):
    """Predictions of the slides of one fold for the strategies not written yet."""
    pred_dir = os.path.join(out, 'predictions')
    todo = [s for s in STRATEGIES if not os.path.exists(os.path.join(pred_dir, f'fold_{fold}_{s}.npz'))]
    if not todo:
        return
    dmin, lipn = build_dmin(cohort, run).to(device), LIPN(cohort.n_classes).to(device)
    for model, name in ((dmin, 'dmin'), (lipn, 'lipn')):
        model.load_state_dict(torch.load(os.path.join(args.run_dir, 'checkpoints', f'{name}_fold_{fold}.pt'),
                                         map_location='cpu', weights_only=True))
        model.eval()
    data = DualBags(cohort, fold_slides(cohort, fold, [args.partition], labels), with_images=True)
    probs = {s: [] for s in todo}
    kept, kept_union, kept_class, n_tiles = [], [], [], []
    for i in tqdm(range(len(data)), desc=f'fold {fold}'):
        try:
            x, images, _ = data[i]
        except (OSError, ValueError) as e:
            print(f'  {data.slides[i].slide_id}: {e}, skipped')
            continue
        x, images = x.to(device).float(), images.to(device)
        with torch.no_grad():
            A, h = dmin.attend(x)
            scores = torch.sigmoid(lipn(images))                              # [N, C]
            if 'hdmil_threshold' in todo:
                masks = (scores > run['threshold']).to(x.dtype)
                probs['hdmil_threshold'].append(torch.softmax(dmin.pool(A, h, masks), 1)[0].cpu().numpy()[None])
                kept_union.append(int((masks.sum(1) > 0).sum()))
                kept_class.append(masks.sum(0).cpu().numpy().astype(int))
            if 'hdmil_topk' in todo:
                order = torch.argsort(scores.max(dim=1).values, descending=True)
                per_budget = []
                for b in budgets:
                    masks = torch.zeros_like(scores)
                    masks[order[:b] if b > 0 else slice(None)] = 1.0
                    per_budget.append(torch.softmax(dmin.pool(A, h, masks), 1)[0].cpu().numpy())
                probs['hdmil_topk'].append(np.stack(per_budget))
        kept.append(data.slides[i])
        n_tiles.append(x.shape[0])
    if 'hdmil_threshold' in todo:
        save_predictions(out, fold, 'hdmil_threshold', np.stack(probs['hdmil_threshold'], axis=1), kept,
                         [int(round(float(np.mean(kept_union))))], kept=np.array(kept_union),
                         kept_per_class=np.stack(kept_class), n_tiles=np.array(n_tiles))
    if 'hdmil_topk' in todo:
        save_predictions(out, fold, 'hdmil_topk', np.stack(probs['hdmil_topk'], axis=1), kept, budgets,
                         n_tiles=np.array(n_tiles))


def evaluate(args):
    cohort = config.load_cohort(args.cohort)
    root = config.output_root(args.output_root)
    args.run_dir = resolve_run(root, cohort, args.run)
    run = read_run(args.run_dir)
    if run.get('model') != 'hdmil':
        raise SystemExit(f'{args.run_dir} is not an hdmil run')
    budgets = [int(b) for b in args.budgets.split(',')]
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    out = args.out or os.path.join(args.run_dir, 'evaluation')
    os.makedirs(out, exist_ok=True)
    checkpoints = os.path.join(args.run_dir, 'checkpoints')
    settings = {'cohort': cohort.name, 'partition': args.partition, 'strategies': list(STRATEGIES),
                'budgets': budgets, 'draws': 1, 'threshold': run['threshold'],
                'hdmil_threshold': 'the method: for each class, DMIN pools the tiles whose LIPN score passes '
                                   'the threshold; k is the mean number of tiles kept (union over the classes), '
                                   'rounded, and the predictions file holds the count per slide',
                'hdmil_topk': 'modification of the method: the k tiles of highest LIPN score (the largest '
                              'sigmoid over the classes) are kept for every class; 0 keeps every tile',
                'dmin': os.path.join(checkpoints, 'dmin_fold_{fold}.pt'),
                'lipn': os.path.join(checkpoints, 'lipn_fold_{fold}.pt')}
    config.record_settings(os.path.join(out, 'evaluation.yaml'), settings)
    print(f'evaluation of {args.run_dir} on {args.partition} -> {out}', flush=True)
    labels = read_labels(cohort)
    for fold in parse_folds(args.folds):
        evaluate_fold(cohort, run, fold, args, out, labels, device, budgets)
        df = write_metrics(out, fold, STRATEGIES)
        at = df[(df.strategy == 'hdmil_threshold') | (df.k == 64)]
        print(f'fold {fold}: ' + ', '.join(f'{r.strategy} k {r.k}: AUROC {r.auroc:.3f}' for r in at.itertuples()),
              flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-hdmil', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train', help='train DMIN and then LIPN on the folds')
    t.add_argument('--cohort', required=True)
    t.add_argument('--folds', default='0', help='fold indices, e.g. 0,1 or 0-9')
    t.add_argument('--stage', default='both', choices=['both', 'dmin', 'lipn'])
    t.add_argument('--run', default='hdmil', help='run name')
    t.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    t.add_argument('--seed', type=int, default=None, help='fold k uses seed + k')
    t.add_argument('--mask-ratio', type=float, default=None, help="target keep rate; defaults to the cohort's")
    t.add_argument('--dmin-epochs', type=int, default=None, help='maximum DMIN epochs')
    t.add_argument('--dmin-stop-epoch', type=int, default=None,
                   help='first epoch at which DMIN is saved and may stop, 50 in HDMIL')
    t.add_argument('--lipn-epochs', type=int, default=None, help='maximum LIPN epochs')
    t.add_argument('--workers', type=int, default=4, help='data loader processes')
    t.add_argument('--device', default=None)
    e = sub.add_parser('evaluate', help='classify the slides of a partition with the trained folds')
    e.add_argument('--cohort', required=True)
    e.add_argument('--run', default='hdmil', help='run name under the output root, or a path')
    e.add_argument('--folds', default='0-9', help='fold indices, e.g. 0,1 or 0-9')
    e.add_argument('--partition', default='test', choices=['train', 'val', 'test'])
    e.add_argument('--budgets', default=','.join(map(str, BUDGETS)),
                   help='tiles kept by hdmil_topk; 0 keeps every tile')
    e.add_argument('--out', default=None, help='output directory, default <run>/evaluation')
    e.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    e.add_argument('--device', default=None)
    args = p.parse_args(argv)
    (train if args.command == 'train' else evaluate)(args)


if __name__ == '__main__':
    main()
