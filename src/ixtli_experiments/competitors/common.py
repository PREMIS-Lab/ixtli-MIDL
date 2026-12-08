"""What the competitor trainers and evaluations share: seeding, the class-balanced sampler,
feature files, and the prediction and metric files of the package's evaluation layout."""
import csv
import os
import random
import time

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import WeightedRandomSampler

from ixtli_experiments.evaluate.degradation import fold_metrics


def seed_all(seed):
    """Seed Python, NumPy and PyTorch (CPU and every GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def balanced_sampler(labels, generator=None):
    """Sampler of ZoomMIL and HDMIL: one epoch draws ``len(labels)`` slides with replacement,
    each with probability inverse to the size of its class."""
    labels = np.asarray(labels)
    counts = np.bincount(labels, minlength=labels.max() + 1)
    weights = torch.as_tensor(len(labels) / counts[labels], dtype=torch.double)
    return WeightedRandomSampler(weights, len(weights), replacement=True, generator=generator)


def read_features(path, key='features'):
    """Features [N, D] in the dtype of the file, level-0 coordinates [N, 2] and their attributes."""
    with h5py.File(path, 'r') as f:
        coords = f['coords']
        return f[key][:], np.asarray(coords[:], dtype=np.int64), dict(coords.attrs)


def load_bags(paths, key, what):
    """Float16 bags of the given slides, read once into memory, keyed like ``paths``."""
    t = time.time()
    out = {}
    for i, (s, p) in enumerate(paths.items()):
        with h5py.File(p, 'r') as f:
            out[s] = torch.from_numpy(np.asarray(f[key][:]).astype(np.float16, copy=False))
        if (i + 1) % 500 == 0:
            print(f'  {what}: {i + 1}/{len(paths)} read, {time.time() - t:.0f} s', flush=True)
    print(f'  {what}: {len(out)} read in {time.time() - t:.0f} s', flush=True)
    return out


def save_atomic(obj, path):
    """``torch.save`` under a temporary name, then renamed."""
    tmp = f'{path}.{os.getpid()}.part'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_history(path, rows):
    """One CSV row per epoch."""
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def save_predictions(out, fold, strategy, probs, slides, budgets, **extra):
    """Write ``predictions/fold_{fold}_{strategy}.npz`` of the evaluation layout.

    Parameters
    ----------
    probs : ndarray, shape (budgets, slides, classes)
        One deterministic draw per budget; stored as ``[budgets, slides, 1, classes]``.
    slides : list of ixtli.data.cohort.Slide
    budgets : sequence of int
    **extra
        Further per-slide arrays stored in the file, such as the tiles each slide cost.
    """
    pred_dir = os.path.join(out, 'predictions')
    os.makedirs(pred_dir, exist_ok=True)
    np.savez_compressed(os.path.join(pred_dir, f'fold_{fold}_{strategy}.npz'),
                        probs=np.asarray(probs, dtype=np.float32)[:, :, None, :],
                        labels=np.array([s.label for s in slides]),
                        slide_ids=np.array([s.slide_id for s in slides]),
                        budgets=np.array(list(budgets)), **extra)


def write_metrics(out, fold, strategies):
    """``fold_{fold}_metrics.csv`` from the predictions of the given strategies; the table."""
    return fold_metrics(out, fold, strategies)


def read_metrics(out, fold):
    return pd.read_csv(os.path.join(out, f'fold_{fold}_metrics.csv'))


def peak_memory(device):
    """Peak GPU memory of the process in GB, or None on the CPU."""
    if not str(device).startswith('cuda') or not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / 1e9
