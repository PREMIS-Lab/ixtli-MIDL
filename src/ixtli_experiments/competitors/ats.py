"""Attention sampling (ATS), its released code adapted to our features and folds.

ATS (Katharopoulos and Fleuret, 2019) classifies a large image from a few patches drawn on a
low-resolution view of it, in one stage. An attention network on the low-resolution view gives
a distribution over the positions of the image; k positions are drawn from it without
replacement, the patches there are read at full resolution and encoded, and a linear classifier
reads the expectation of their features under the attention, estimated from the k draws without
bias. The gradient reaches the attention network through the released estimator, and an entropy
regularizer keeps the attention from collapsing early.

Here the low-resolution view is the 1024 px thumbnail of ixtli, and a position is a tile of the
20x grid: the probability of a tile is the attention's mass on the thumbnail pixels it covers,
over the pixels covered by tissue tiles. The pieces follow the released code
(github.com/idiap/attention-sampling, MIT licence) and the histopathology experiment of the
paper (appendix H.2):

attention network
    Three 3x3 convolutions with 8, 8 and 1 channels, ``same`` padding, ReLU after the first two
    (the paper's histopathology network; the released MNIST script, which has the same layers,
    uses tanh), Glorot-uniform weights, then the softmax over the positions smoothed as
    ``p (1 - s) + s / N`` with ``s = 1e-5`` (``SampleSoftmax`` of that script).
draw
    k tiles without replacement by the Gumbel-max trick, in the order drawn
    (``_sample_without_replacement``).
expectation
    ``_expected_without_replacement``: the unbiased estimator of the expected feature from a
    draw without replacement, with its custom gradient for the attention and the features,
    weights ``1 / k`` (:class:`ExpectedWithoutReplacement`). Its value is unbiased and its
    gradient with respect to the features is exact; its gradient with respect to the attention
    is the released formula, used as is, whose expectation over the draws is not the gradient
    of the expected value (exact enumeration on small cases, where the score-function estimator
    is).
classifier and loss
    A linear layer and softmax on the expected feature, the cross-entropy, plus the entropy
    regularizer ``0.01 * sum_i p_i log(p_i + 1e-6)`` averaged over the batch
    (``multinomial_entropy(0.01)``).
training
    Adam with learning rate 1e-3 and the norm of each gradient clipped at 1 (Keras's
    ``clipnorm``, the released scripts' default), 30,000 updates (H.2) of 32 slides, and the
    released brightness and contrast augmentation (``ImageLinearTransform``: ``a I + b`` with
    ``a`` in [0.8, 1.2] and ``b`` in [-0.1, 0.1], on 80% of the images), on the thumbnail.

Adaptations to our comparison: the feature network is the frozen tile encoder of every method,
CONCH v1.5 (the released feature networks are trained from pixels); the draw is restricted to
the tissue tiles, which are the only positions with features; one model is trained per budget
k; the checkpoint is the one of highest validation AUROC, evaluated every 500 updates on one
draw per slide, as every model of the comparison is chosen on the validation partition. At test
time every slide is classified from 30 draws of k tiles and the metrics are averaged over the
draws, as for every method that draws: the strategy ``ats``, one budget per k.

A trained model can also be evaluated at other budgets (``--evaluate-trained K``): the model of
budget ``K`` of each fold classifies the test slides from 30 draws at every budget of
``--budgets`` (0 for every tile), with the seed of its own evaluation, so that at ``K`` it repeats
it; the predictions and metrics go to ``evaluation_trained_k{K}/`` (or the directory of
``--evaluation``), strategy ``ats``.

Outputs under ``<output root>/<cohort>/<run>/`` (the run defaults to ``ats``): ``run.yaml``,
``checkpoints/ats_k{k}_fold_{f}.pt``, ``history/ats_k{k}_fold_{f}.csv``,
``evaluation/parts/fold_{f}_k{k}.npz`` (the test probabilities of one budget) and, once every
budget of a fold is done, ``evaluation/predictions/fold_{f}_ats.npz`` with its metrics. What is
written is skipped.

References
----------
Katharopoulos, A., Fleuret, F. Processing megapixel images with deep attention-sampling models.
ICML 2019.

Usage::

    python -m ixtli_experiments.competitors.ats --cohort cohorts/tcga_brca_er/cohort.yaml --folds 0-9 --budgets 64,4
    python -m ixtli_experiments.competitors.ats --cohort cohorts/tcga_brca_er/cohort.yaml --folds 0-9 \\
        --evaluate-trained 64 --budgets 4096,2048,1024,512,256,128,64,32,16,8,4,0
    python -m ixtli_experiments.competitors.ats --cohort cohorts/tcga_brca_er/cohort.yaml --folds 0-9 \\
        --evaluate-trained 64 --budgets 256 --evaluation evaluation_trained_k64_k256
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
from ixtli_experiments.competitors.common import load_bags, save_atomic, seed_all, write_history, write_metrics
from ixtli.data.cohort import fold_slides, read_labels
from ixtli.data.slides import ThumbnailCache
from ixtli.metrics import auroc
from ixtli.train.ixtli import parse_folds

RECIPE = {'channels': 8, 'smooth': 1e-5, 'entropy': 0.01, 'entropy_eps': 1e-6, 'lr': 1e-3, 'clipnorm': 1.0,
          'updates': 30000, 'batch': 32, 'augment_a': (0.8, 1.2), 'augment_b': (-0.1, 0.1),
          'augment_p': 0.8, 'thumbnail': 1024, 'validate_every': 500, 'test_draws': 30}
STRATEGY = 'ats'
BUDGETS = (64, 4)


def glorot_(module):
    """Keras's default initialization: Glorot-uniform weights, zero biases."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    return module


class AttentionNetwork(nn.Module):
    """The attention network of the paper's histopathology experiment: one logit per pixel of
    the low-resolution view."""

    def __init__(self, channels=8):
        super().__init__()
        self.net = glorot_(nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(channels, 1, 3, padding=1)))

    def forward(self, images):
        return self.net(images)[:, 0]


def exclusive_cumsum(x, dim=1):
    return torch.cumsum(x, dim=dim) - x


class ExpectedWithoutReplacement(torch.autograd.Function):
    """The released ``_expected_without_replacement``: an unbiased estimate of the expectation
    of the features under the attention from samples drawn without replacement, in the order
    drawn, and its gradient with respect to the sampled attention and the features.

    Inputs: ``weights`` [B, n], ``attention`` [B, n] (the probability of each sample, in the
    order drawn), ``features`` [B, n, D]. Returns [B, D].
    """

    @staticmethod
    def forward(ctx, weights, attention, features):
        a = attention.unsqueeze(-1)
        pm = 1 - exclusive_cumsum(attention)                      # mass left before each draw
        f_est = exclusive_cumsum(a * features) + pm.unsqueeze(-1) * features
        ctx.save_for_backward(weights, attention, features, pm, f_est)
        return (weights.unsqueeze(-1) * f_est).sum(1)

    @staticmethod
    def backward(ctx, grad):
        weights, attention, features, pm, f_est = ctx.saved_tensors
        n = attention.shape[1]
        rng = torch.arange(n, device=attention.device, dtype=attention.dtype)
        g = grad.unsqueeze(1)
        probs = (attention / pm).unsqueeze(-1)
        ga1 = f_est / probs
        ga2 = exclusive_cumsum(features) - rng.view(1, n, 1) * features
        ga = (g * (ga1 + ga2)).sum(-1) * weights
        gf = None
        if ctx.needs_input_grad[2]:
            gf = (pm.unsqueeze(-1) + (n - 1 - rng).view(1, n, 1) * attention.unsqueeze(-1))
            gf = weights.unsqueeze(-1) * gf * g
        return None, ga, gf


def expected_without_replacement(attention, features, weights=None):
    if weights is None:
        weights = torch.full_like(attention, 1.0 / attention.shape[1])
    return ExpectedWithoutReplacement.apply(weights, attention, features)


def sample_without_replacement(probs, k, generator=None):
    """The released sampler: the top k of ``log p + Gumbel``, in decreasing order, which is the
    order of a sequential draw without replacement."""
    u = torch.rand(probs.shape, device=probs.device, generator=generator).clamp(1e-12, 1 - 1e-12)
    return torch.topk(torch.log(probs) - torch.log(-torch.log(u)), k).indices


def entropy_regularizer(probs, strength, eps):
    """``multinomial_entropy``: ``strength * sum_i p_i log(p_i + eps)``, which lowers the loss as
    the entropy grows; summed here per slide, averaged over the batch by the caller."""
    return strength * (probs * torch.log(probs + eps)).sum()


def tile_blocks(coords, size0, level0, size):
    """The thumbnail pixels each tile covers: top-left column and row, width and height, int64.

    The thumbnail is the slide stretched to ``size x size``, so a tile at level-0 ``(x, y)`` of
    side ``size0`` covers columns ``x W' .. (x + size0) W'`` with ``W' = size / W``; every tile
    covers at least one pixel.
    """
    w, h = level0
    x0 = np.floor(coords[:, 0] / w * size).astype(np.int64)
    y0 = np.floor(coords[:, 1] / h * size).astype(np.int64)
    x1 = np.ceil((coords[:, 0] + size0) / w * size).astype(np.int64)
    y1 = np.ceil((coords[:, 1] + size0) / h * size).astype(np.int64)
    x0, y0 = np.clip(x0, 0, size - 1), np.clip(y0, 0, size - 1)
    bw = np.clip(x1, x0 + 1, size) - x0
    bh = np.clip(y1, y0 + 1, size) - y0
    return np.stack([x0, y0, bw, bh], 1)


def tissue_mask(blocks, size):
    """Boolean [size, size]: the thumbnail pixels covered by at least one tile."""
    x0, y0, bw, bh = (blocks[:, i] for i in range(4))
    d = np.zeros((size + 1, size + 1), dtype=np.int64)
    np.add.at(d, (y0, x0), 1)
    np.add.at(d, (y0, x0 + bw), -1)
    np.add.at(d, (y0 + bh, x0), -1)
    np.add.at(d, (y0 + bh, x0 + bw), 1)
    return np.cumsum(np.cumsum(d, 0), 1)[:size, :size] > 0


def tile_probabilities(logit_map, blocks, smooth, mask):
    """Probability of every tile: the softmax of the attention over the pixels covered by tissue
    tiles (``mask``), summed over each tile's pixels, then smoothed. ``blocks`` [N, 4] on the
    device.

    The mass of a tile's rectangle of pixels is read from the integral image of
    ``exp(logit - max)`` over the tissue pixels, in double precision, four values per tile; the
    maximum is taken over the tissue, so the largest tissue pixel counts 1 whatever the
    attention does on the background.
    """
    size = logit_map.shape[-1]
    shifted = logit_map - logit_map.masked_fill(~mask, float('-inf')).max().detach()
    e = torch.exp(shifted.masked_fill(~mask, float('-inf')).double())
    integral = F.pad(torch.cumsum(torch.cumsum(e, 0), 1), (1, 0, 1, 0)).reshape(-1)
    x0, y0 = blocks[:, 0], blocks[:, 1]
    x1, y1 = x0 + blocks[:, 2], y0 + blocks[:, 3]
    w = size + 1
    mass = integral[y1 * w + x1] - integral[y0 * w + x1] - integral[y1 * w + x0] + integral[y0 * w + x0]
    p = (mass.clamp_min(0) / mass.clamp_min(0).sum()).float()
    if 0 < smooth < 1:
        p = p * (1 - smooth) + smooth / p.numel()
    return p


class ATS(nn.Module):
    """Attention network and linear classifier; the features come from outside."""

    def __init__(self, dim, n_classes, channels=8):
        super().__init__()
        self.attention = AttentionNetwork(channels)
        self.classifier = glorot_(nn.Linear(dim, n_classes))

    def slide(self, logit_map, blocks, mask, bag, k, smooth, generator=None):
        """Class logits of one slide from one draw of ``k`` tiles, and the tile distribution."""
        p = tile_probabilities(logit_map, blocks, smooth, mask)
        idx = sample_without_replacement(p, min(k, p.numel()), generator)
        feats = bag[idx.cpu()].to(logit_map.device).float()
        z = expected_without_replacement(p[idx].unsqueeze(0), feats.unsqueeze(0))[0]
        return self.classifier(z), p


def augment(images, recipe, generator):
    """The released ``ImageLinearTransform``: ``a I + b`` on a fraction ``p`` of the images."""
    n = images.shape[0]
    shape = (n, 1, 1, 1)
    a = torch.empty(shape, device=images.device).uniform_(*recipe['augment_a'], generator=generator)
    b = torch.empty(shape, device=images.device).uniform_(*recipe['augment_b'], generator=generator)
    m = (torch.rand(shape, device=images.device, generator=generator) < recipe['augment_p']).float()
    a = m * a + 1 - m
    b = m * b
    return a * images + b


class Slides:
    """Thumbnails, tile blocks and feature bags of a list of slides, held in memory."""

    def __init__(self, cohort, slides, root, size):
        cache = ThumbnailCache(cohort, config.cache_dir(root, cohort), size)
        cache.fill([s.slide_id for s in slides])
        self.thumbs, self.blocks, self.masks = {}, {}, {}
        t = time.time()
        for s in slides:
            thumb, level0 = cache.get(s.slide_id)
            with h5py.File(cohort.coords_path(s.slide_id), 'r') as f:
                coords = np.asarray(f['coords'][:], dtype=np.int64)
                size0 = int(f['coords'].attrs['patch_size_level0'])
            self.thumbs[s.slide_id] = torch.from_numpy(np.ascontiguousarray(thumb)).permute(2, 0, 1).contiguous()
            blocks = tile_blocks(coords, size0, level0, size)
            self.blocks[s.slide_id] = torch.from_numpy(blocks)
            self.masks[s.slide_id] = torch.from_numpy(tissue_mask(blocks, size))
        print(f'  thumbnails and tile blocks of {len(slides)} slides in {time.time() - t:.0f} s', flush=True)
        self.bags = load_bags({s.slide_id: s.features for s in slides}, cohort.feature_key, '20x bags')
        self.row = {s.slide_id: i for i, s in enumerate(slides)}
        self.on_device = None

    def to(self, device):
        """Keep every thumbnail (uint8) and tile block on the device, read there at each step."""
        self.on_device = torch.stack([self.thumbs[s] for s in self.row]).to(device)
        self.blocks = {s: b.to(device) for s, b in self.blocks.items()}
        self.masks = {s: m.to(device) for s, m in self.masks.items()}
        return self

    def images(self, slides, device):
        if self.on_device is not None:
            rows = torch.tensor([self.row[s.slide_id] for s in slides], device=self.on_device.device)
            return self.on_device[rows].float().div_(255.0)
        return torch.stack([self.thumbs[s.slide_id] for s in slides]).to(device).float().div_(255.0)


def predict(model, data, slides, k, device, draws, seed):
    """Class probabilities [draws, slides, classes], one draw of k tiles per slide and column."""
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    out = np.zeros((draws, len(slides), model.classifier.out_features), dtype=np.float32)
    with torch.no_grad():
        for j in range(0, len(slides), 16):
            part = slides[j:j + 16]
            maps = model.attention(data.images(part, device))
            for i, s in enumerate(part):
                blocks = data.blocks[s.slide_id].to(device)
                for t in range(draws):
                    logits, _ = model.slide(maps[i], blocks, data.masks[s.slide_id], data.bags[s.slide_id], k,
                                            RECIPE['smooth'], gen)
                    out[t, j + i] = torch.softmax(logits, -1).cpu().numpy()
    return out


def train_one(cohort, data, k, fold, seed, labels, out, device):
    """Train the model of one budget on one fold; return its test probabilities [draws, slides, C]."""
    ckpt = os.path.join(out, 'checkpoints', f'ats_k{k}_fold_{fold}.pt')
    history = os.path.join(out, 'history', f'ats_k{k}_fold_{fold}.csv')
    train, val, test = (fold_slides(cohort, fold, [p], labels) for p in ('train', 'val', 'test'))
    model = ATS(cohort.feature_dim, cohort.n_classes, RECIPE['channels']).to(device)
    if not (os.path.exists(ckpt) and os.path.exists(history)):
        seed_all(seed)
        opt = torch.optim.Adam(model.parameters(), lr=RECIPE['lr'])
        gen = torch.Generator(device=device).manual_seed(seed)
        rng = np.random.default_rng(seed)
        y_val = np.array([s.label for s in val])
        order, pos, best, log, t0, total, n_steps = rng.permutation(len(train)), 0, -1.0, [], time.time(), 0.0, 0
        for step in range(1, RECIPE['updates'] + 1):
            model.train()
            if pos + RECIPE['batch'] > len(order):
                order, pos = rng.permutation(len(train)), 0
            batch = [train[i] for i in order[pos:pos + RECIPE['batch']]]
            pos += RECIPE['batch']
            maps = model.attention(augment(data.images(batch, device), RECIPE, gen))
            loss = 0.0
            for i, s in enumerate(batch):
                logits, p = model.slide(maps[i], data.blocks[s.slide_id].to(device), data.masks[s.slide_id].to(device),
                                        data.bags[s.slide_id], k, RECIPE['smooth'], gen)
                loss = loss + F.cross_entropy(logits.unsqueeze(0), torch.tensor([s.label], device=device))
                loss = loss + entropy_regularizer(p, RECIPE['entropy'], RECIPE['entropy_eps'])
            loss = loss / len(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            for prm in model.parameters():                  # Keras's clipnorm: each gradient on its own
                if prm.grad is not None:
                    torch.nn.utils.clip_grad_norm_([prm], RECIPE['clipnorm'])
            opt.step()
            total, n_steps = total + loss.item(), n_steps + 1
            if step % RECIPE['validate_every'] == 0 or step == RECIPE['updates']:
                p_val = predict(model, data, val, k, device, 1, seed + 1)[0]
                auc = float(auroc(y_val, p_val))
                auc = -1.0 if np.isnan(auc) else auc
                log.append({'update': step, 'train_loss': total / n_steps, 'val_auroc': auc,
                            'seconds': round(time.time() - t0, 1)})
                print(f'  k {k} fold {fold} update {step}: loss {total / n_steps:.4f}, val AUROC {auc:.4f}, '
                      f'{time.time() - t0:.0f} s', flush=True)
                total, n_steps, t0 = 0.0, 0, time.time()
                if auc > best:
                    best = auc
                    save_atomic(model.state_dict(), ckpt)
        write_history(history, log)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    return predict(model, data, test, k, device, RECIPE['test_draws'], seed + 2), test


def evaluate_trained(cohort, k_train, budgets, folds, seed, labels, root, out, device, evaluation=None):
    """Evaluate the model of budget ``k_train`` of each fold at every budget of ``budgets`` (0 for
    every tile) on its test slides, into the directory ``evaluation`` of the run (by default
    ``evaluation_trained_k{k_train}``); skips the folds whose predictions exist."""
    ev = os.path.join(out, evaluation or f'evaluation_trained_k{k_train}')
    os.makedirs(os.path.join(ev, 'predictions'), exist_ok=True)
    for f in folds:
        path = os.path.join(ev, 'predictions', f'fold_{f}_{STRATEGY}.npz')
        if os.path.exists(path):
            continue
        ckpt = os.path.join(out, 'checkpoints', f'ats_k{k_train}_fold_{f}.pt')
        if not os.path.exists(ckpt):
            print(f'fold {f}: no model of budget {k_train}, skipped', flush=True)
            continue
        test = fold_slides(cohort, f, ['test'], labels)
        data = Slides(cohort, test, root, RECIPE['thumbnail']).to(device)
        model = ATS(cohort.feature_dim, cohort.n_classes, RECIPE['channels']).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        t0 = time.time()
        # Every budget repeats the draws of the model's own evaluation (same seed); budget 0 draws
        # every tile, the largest k that a slide allows.
        probs = [predict(model, data, test, k if k > 0 else 10 ** 9, device, RECIPE['test_draws'], seed + f + 2)
                 for k in budgets]
        stacked = np.stack([pr.transpose(1, 0, 2) for pr in probs])          # [budgets, slides, draws, C]
        np.savez_compressed(path, probs=stacked, labels=np.array([s.label for s in test]),
                            slide_ids=np.array([s.slide_id for s in test]), budgets=np.array(budgets))
        table = write_metrics(ev, f, [STRATEGY])
        print(f'fold {f}, model of k {k_train}, {time.time() - t0:.0f} s: '
              + ', '.join(f'k {r.k}: {r.auroc:.4f}' for r in table.itertuples()), flush=True)
        del data


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m ixtli_experiments.competitors.ats', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--folds', default='0-9', help='fold indices, e.g. 0,3 or 0-9')
    p.add_argument('--budgets', default=','.join(map(str, BUDGETS)), help='budgets k, one model each')
    p.add_argument('--seed', type=int, default=32, help='fold f uses seed + f')
    p.add_argument('--run', default='ats')
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--device', default=None)
    p.add_argument('--evaluate-trained', type=int, default=None, metavar='K',
                   help='evaluate the trained models of budget K at every budget of --budgets (0: every tile)')
    p.add_argument('--evaluation', default=None,
                   help='directory of the run for --evaluate-trained, default evaluation_trained_k{K}')
    args = p.parse_args(argv)
    folds, budgets = parse_folds(args.folds), sorted((int(b) for b in args.budgets.split(',')), reverse=True)
    cohort = config.load_cohort(args.cohort)
    root = config.output_root(args.output_root)
    out = config.run_dir(root, cohort, args.run)
    if args.evaluate_trained is not None:
        device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'ats on {cohort.name}: models of k {args.evaluate_trained}, folds {folds}, budgets {budgets}', flush=True)
        evaluate_trained(cohort, args.evaluate_trained, budgets, folds, args.seed, read_labels(cohort), root, out,
                         device, args.evaluation)
        return
    ev = os.path.join(out, 'evaluation')
    for d in ('checkpoints', 'history', os.path.join('evaluation', 'parts'), os.path.join('evaluation', 'predictions')):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'ats', 'cohort': cohort.name, 'seed': args.seed,
                            **{k: list(v) if isinstance(v, tuple) else v for k, v in RECIPE.items()}})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True           # every step convolves thumbnails of one size
    labels = read_labels(cohort)
    todo = [f for f in folds if not os.path.exists(os.path.join(ev, 'predictions', f'fold_{f}_{STRATEGY}.npz'))]
    print(f'ats on {cohort.name}: folds {todo}, budgets {budgets} -> {out}', flush=True)
    if not todo:
        return
    every = {}
    for f in todo:
        for s in fold_slides(cohort, f, ['train', 'val', 'test'], labels):
            every[s.slide_id] = s
    data = Slides(cohort, [every[s] for s in sorted(every)], root, RECIPE['thumbnail']).to(device)
    for f in todo:
        probs, test = [], None
        for k in budgets:
            part = os.path.join(ev, 'parts', f'fold_{f}_k{k}.npz')
            if os.path.exists(part):
                z = np.load(part)
                probs.append(z['probs'])
                continue
            pr, test = train_one(cohort, data, k, f, args.seed + f, labels, out, device)
            np.savez_compressed(part, probs=pr, slide_ids=np.array([s.slide_id for s in test]))
            probs.append(pr)
        test = test or fold_slides(cohort, f, ['test'], labels)
        stacked = np.stack([pr.transpose(1, 0, 2) for pr in probs])          # [budgets, slides, draws, C]
        np.savez_compressed(os.path.join(ev, 'predictions', f'fold_{f}_{STRATEGY}.npz'), probs=stacked,
                            labels=np.array([s.label for s in test]), slide_ids=np.array([s.slide_id for s in test]),
                            budgets=np.array(budgets))
        table = write_metrics(ev, f, [STRATEGY])
        print(f'fold {f}: ' + ', '.join(f'k {r.k}: AUROC {r.auroc:.4f}' for r in table.itertuples()), flush=True)


if __name__ == '__main__':
    main()
