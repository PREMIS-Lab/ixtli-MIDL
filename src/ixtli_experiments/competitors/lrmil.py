"""LRMIL's slide-level distillation, trained and evaluated on the features of the frozen encoder.

LRMIL (Shin and Jeong, 2026) classifies a slide from its tiles at a low magnification with an
attention MIL that a teacher MIL on the 20x tiles guides during training. A tile at 5x or 10x
covers the 4 x 4 or 2 x 2 tiles at 20x that share its region (the grids of
``ixtli_experiments.data.multiscale``), and the guidance passes through that correspondence:

teacher
    An attention MIL (attention network of hidden width 128, linear classifier, the model of the
    released code) trained on the 20x features with the cross-entropy; the checkpoint is the epoch
    of highest validation AUROC. Its attention logits and logits for every slide are kept for
    the students, and its test predictions are the strategy ``lrmil_teacher``.
student
    The same model with an instance classifier, trained on the 5x or 10x features with
    ``lambda_ce CE + lambda_bag KL(teacher || student logits) + lambda_soft KL(guided || student
    attention) + lambda_hard L_hard``. The guided attention of a tile is the mean of the
    teacher's attention logits over the 20x tiles it covers, and ``L_hard`` is the cross-entropy
    of the instance classifier on the ``topk`` tiles of highest guided attention (label 1) and
    the ``topk`` of lowest (label 0); both KL terms are taken at temperature 1. The checkpoint is
    the epoch of highest validation AUROC. At inference the student reads the tiles of its
    magnification alone; its test predictions are the strategies ``lrmil_5x`` and ``lrmil_10x``.

Both read the features of the frozen tile encoder, the features of every method of the
comparison. LRMIL's first stage fine-tunes a copy of the encoder on the low-magnification tiles
so that its tokens match the class tokens of the 20x tiles; in the paper's ablation it raises the
AUC of the low-resolution student by 0.2 to 0.9 points, and the losses of the second stage by
1.0 to 2.2 more.

The recipe is the paper's (Adam with learning rate 1e-4, early stopping with patience 20,
``lambda_bag`` 0.5, ``lambda_soft`` 0.5, ``lambda_hard`` 0.3, ``topk`` 4) and the released code's
(plain attention of width 128, one slide per step, unit temperatures, its loss functions), with
at most 200 epochs.

Outputs under ``<output root>/<cohort>/<run>/`` (the run defaults to ``lrmil``): checkpoints,
``teacher/fold_{k}.h5`` (attention logits and logits per slide), ``history/``, and the test
predictions in the evaluation layout of the package under ``evaluation`` (budget 0: every tile
of the magnification). A fold with predictions is skipped.

References
----------
Shin, Y., Jeong, W.-K. LRMIL: efficient low-resolution multiple instance learning via
high-resolution knowledge distillation for whole slide image classification. MICCAI 2026.
Code: https://github.com/hvcl/LRMIL.

Usage, with a cohort file that has the competitors block::

    python -m ixtli_experiments.competitors.lrmil teacher --cohort cohorts/tcga_brca_er/cohort.yaml
    python -m ixtli_experiments.competitors.lrmil student --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --low 5x,10x
"""
import argparse
import csv
import os
import time

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ixtli import config
from ixtli_experiments.competitors.common import load_bags, save_atomic, save_predictions, seed_all, write_metrics
from ixtli.data.cohort import fold_slides, read_labels
from ixtli_experiments.data.multiscale import child_table
from ixtli.metrics import auroc

RECIPE = {'attention_hidden': 128, 'lr': 1e-4, 'max_epochs': 200, 'patience': 20,
          'lambda_ce': 1.0, 'lambda_bag': 0.5, 'lambda_soft': 0.5, 'lambda_hard': 0.3,
          'temperature_bag': 1.0, 'temperature_attn': 1.0, 'topk': 4}
TEACHER = 'lrmil_teacher'
LOWS = ('5x', '10x')
STRATEGIES = [TEACHER] + [f'lrmil_{m}' for m in LOWS]


class AttentionMIL(nn.Module):
    """Attention MIL of the released code: attention network of width ``hidden``, softmax
    pooling, linear classifier, and for the student an instance classifier.

    ``forward`` returns the logits [C] and the attention logits [N].
    """

    def __init__(self, dim, n_classes, hidden=128, instance=False):
        super().__init__()
        self.attention = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.cls = nn.Linear(dim, n_classes)
        self.inst_classifier = nn.Linear(dim, 2) if instance else None

    def forward(self, x):
        a = self.attention(x).squeeze(1)
        bag = (torch.softmax(a, dim=0).unsqueeze(1) * x).sum(0)
        return self.cls(bag), a


def bag_kd_loss(student_logits, teacher_logits, temperature):
    log_p = F.log_softmax(student_logits / temperature, dim=-1).unsqueeze(0)
    q = F.softmax(teacher_logits / temperature, dim=-1).unsqueeze(0)
    return F.kl_div(log_p, q, reduction='batchmean') * temperature ** 2


def attention_kl_loss(student_attn, guided, temperature):
    log_p = F.log_softmax(student_attn / temperature, dim=0)
    q = F.softmax(guided / temperature, dim=0)
    return F.kl_div(log_p, q, reduction='batchmean') * temperature ** 2


def hard_instance_loss(feats, guided, inst_classifier, k):
    k = min(k, guided.numel() // 2)
    if k < 1:
        return feats.new_zeros(())
    top = torch.topk(guided, k).indices
    bottom = torch.topk(-guided, k).indices
    y = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(feats.device)
    return F.cross_entropy(inst_classifier(torch.cat([feats[top], feats[bottom]])), y)


def parse_folds(text):
    """Fold indices from ``0,3,5`` or ``0-9``."""
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def write_rows(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def low_path(cohort, low, slide_id):
    return cohort.competitor_path(f'features_{low}', slide_id)


def coords_of(path):
    """Level-0 coordinates of a feature file and the level-0 side of its tiles."""
    with h5py.File(path, 'r') as f:
        return np.asarray(f['coords'][:], dtype=np.int64), int(f['coords'].attrs['patch_size_level0'])


def predict(model, slides, bags, device):
    model.eval()
    with torch.no_grad():
        return np.stack([torch.softmax(model(bags[s.slide_id].to(device).float())[0], -1).cpu().numpy()
                         for s in slides])


def fit(model, loss_of, train, val, bags, seed, device, ckpt, history, name):
    """Train one slide per step in a shuffled order, keep the epoch of highest validation AUROC
    and stop after ``patience`` epochs without improvement; the model is left at that epoch."""
    opt = torch.optim.Adam(model.parameters(), lr=RECIPE['lr'])
    rng = np.random.default_rng(seed)
    y_val = np.array([s.label for s in val])
    best, since, rows = -1.0, 0, []
    for epoch in range(RECIPE['max_epochs']):
        t = time.time()
        model.train()
        total = 0.0
        for i in rng.permutation(len(train)):
            loss = loss_of(train[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        auc = float(auroc(y_val, predict(model, val, bags, device)))
        auc = -1.0 if np.isnan(auc) else auc
        rows.append({'epoch': epoch, 'train_loss': total / len(train), 'val_auroc': auc,
                     'seconds': round(time.time() - t, 1)})
        print(f'  {name} epoch {epoch}: loss {total / len(train):.4f}, val AUROC {auc:.4f}, '
              f'{time.time() - t:.0f} s', flush=True)
        if auc > best:
            best, since = auc, 0
            save_atomic(model.state_dict(), ckpt)
        else:
            since += 1
            if since >= RECIPE['patience']:
                break
    write_rows(history, rows)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    model.eval()
    return best


def teacher(args, cohort, out, labels, device):
    ev = os.path.join(out, 'evaluation')
    todo = [k for k in args.folds
            if not os.path.exists(os.path.join(ev, 'predictions', f'fold_{k}_{TEACHER}.npz'))]
    print(f'teacher: folds {todo} to train', flush=True)
    if not todo:
        return
    every = fold_slides(cohort, todo[0], ['train', 'val', 'test'], labels)
    bags = load_bags({s.slide_id: s.features for s in every}, cohort.feature_key, '20x bags')
    for k in todo:
        seed_all(args.seed + k)
        train, val, test = (fold_slides(cohort, k, [p], labels) for p in ('train', 'val', 'test'))
        model = AttentionMIL(cohort.feature_dim, cohort.n_classes, RECIPE['attention_hidden']).to(device)

        def loss_of(s):
            logits, _ = model(bags[s.slide_id].to(device).float())
            return F.cross_entropy(logits.unsqueeze(0), torch.tensor([s.label], device=device))

        best = fit(model, loss_of, train, val, bags, args.seed + k, device,
                   os.path.join(out, 'checkpoints', f'teacher_fold_{k}.pt'),
                   os.path.join(out, 'history', f'teacher_fold_{k}.csv'), f'teacher fold {k}')
        path = os.path.join(out, 'teacher', f'fold_{k}.h5')
        tmp = f'{path}.{os.getpid()}.part'
        with torch.no_grad(), h5py.File(tmp, 'w') as f:
            for s in every:
                logits, a = model(bags[s.slide_id].to(device).float())
                f.create_dataset(f'{s.slide_id}/attention', data=a.cpu().numpy().astype(np.float32))
                f.create_dataset(f'{s.slide_id}/logits', data=logits.cpu().numpy().astype(np.float32))
            f.attrs['val_auroc'] = best
        os.replace(tmp, path)
        save_predictions(ev, k, TEACHER, predict(model, test, bags, device)[None], test, [0],
                         tiles=np.array([len(bags[s.slide_id]) for s in test]))
        table = write_metrics(ev, k, STRATEGIES)
        print(f'teacher fold {k}: val AUROC {best:.4f}, test AUROC '
              f'{float(table.set_index("strategy").auroc[TEACHER]):.4f}', flush=True)


def student(args, cohort, out, labels, device):
    ev = os.path.join(out, 'evaluation')
    lows = args.low.split(',')
    todo = {m: [k for k in args.folds
                if not os.path.exists(os.path.join(ev, 'predictions', f'fold_{k}_lrmil_{m}.npz'))] for m in lows}
    print(f'students: {todo} to train', flush=True)
    if not any(todo.values()):
        return
    every = fold_slides(cohort, 0, ['train', 'val', 'test'], labels)
    c20 = {s.slide_id: coords_of(cohort.coords_path(s.slide_id)) for s in every}
    for m in lows:
        if not todo[m]:
            continue
        paths = {s.slide_id: low_path(cohort, m, s.slide_id) for s in every}
        bags = load_bags(paths, 'features', f'{m} bags')
        tables = {}
        for s in every:
            c, size = coords_of(paths[s.slide_id])
            tables[s.slide_id] = child_table(c, size, *c20[s.slide_id])
        for k in todo[m]:
            seed_all(args.seed + k)
            guided, t_logits = {}, {}
            with h5py.File(os.path.join(out, 'teacher', f'fold_{k}.h5'), 'r') as f:
                for s in every:
                    a = f[f'{s.slide_id}/attention'][:]
                    t = tables[s.slide_id]
                    vals = np.where(t >= 0, a[np.maximum(t, 0)], 0.0).sum(1)
                    guided[s.slide_id] = torch.from_numpy((vals / np.maximum((t >= 0).sum(1), 1)).astype(np.float32))
                    t_logits[s.slide_id] = torch.from_numpy(f[f'{s.slide_id}/logits'][:])
            train, val, test = (fold_slides(cohort, k, [p], labels) for p in ('train', 'val', 'test'))
            model = AttentionMIL(cohort.feature_dim, cohort.n_classes, RECIPE['attention_hidden'],
                                 instance=True).to(device)

            def loss_of(s):
                x = bags[s.slide_id].to(device).float()
                g = guided[s.slide_id].to(device)
                logits, a = model(x)
                loss = RECIPE['lambda_ce'] * F.cross_entropy(logits.unsqueeze(0), torch.tensor([s.label], device=device))
                loss = loss + RECIPE['lambda_bag'] * bag_kd_loss(logits, t_logits[s.slide_id].to(device),
                                                                 RECIPE['temperature_bag'])
                if g.sum().abs() > 1e-6:
                    loss = loss + RECIPE['lambda_soft'] * attention_kl_loss(a, g, RECIPE['temperature_attn'])
                    loss = loss + RECIPE['lambda_hard'] * hard_instance_loss(x, g, model.inst_classifier, RECIPE['topk'])
                return loss

            fit(model, loss_of, train, val, bags, args.seed + k, device,
                os.path.join(out, 'checkpoints', f'student_{m}_fold_{k}.pt'),
                os.path.join(out, 'history', f'student_{m}_fold_{k}.csv'), f'student {m} fold {k}')
            save_predictions(ev, k, f'lrmil_{m}', predict(model, test, bags, device)[None], test, [0],
                             tiles=np.array([len(bags[s.slide_id]) for s in test]))
            table = write_metrics(ev, k, STRATEGIES)
            print(f'student {m} fold {k}: test AUROC '
                  f'{float(table.set_index("strategy").auroc[f"lrmil_{m}"]):.4f}', flush=True)
        del bags


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m ixtli_experiments.competitors.lrmil', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('stage', choices=['teacher', 'student'])
    p.add_argument('--cohort', required=True, help='cohort file with the competitors block')
    p.add_argument('--low', default=','.join(LOWS), help='magnifications of the students, from 5x and 10x')
    p.add_argument('--folds', default='0-9')
    p.add_argument('--seed', type=int, default=32)
    p.add_argument('--run', default='lrmil')
    p.add_argument('--output-root', default=None)
    p.add_argument('--device', default=None)
    args = p.parse_args(argv)
    args.folds = parse_folds(args.folds)
    cohort = config.load_cohort(args.cohort)
    out = config.run_dir(config.output_root(args.output_root), cohort, args.run)
    for d in ('checkpoints', 'history', 'teacher'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    config.record_settings(os.path.join(out, 'run.yaml'),
                           {'model': 'lrmil', 'cohort': cohort.name, 'seed': args.seed, **RECIPE})
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    {'teacher': teacher, 'student': student}[args.stage](args, cohort, out, read_labels(cohort), device)


if __name__ == '__main__':
    main()
