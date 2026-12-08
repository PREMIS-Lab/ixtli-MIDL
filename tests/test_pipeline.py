"""Training, evaluation and figures on a small synthetic cohort, on the CPU."""
import csv
import os

import h5py
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ixtli_experiments.data.multiscale import coarser_grid
from ixtli_experiments.evaluate import degradation
from ixtli_experiments.evaluate.strategies import STRATEGIES
from ixtli_experiments.plots import degradation as plot_degradation
from ixtli_experiments.plots import site
from ixtli_experiments.plots import training as plot_training
from ixtli_experiments.train import clam as train_clam
from ixtli.train import ixtli as train_ixtli
from ixtli_experiments.train import mil as train_mil
from ixtli_experiments.train import thumbnail as train_thumbnail

DIM, SIZE = 16, 512
STEP = 16  # level-0 side of a 20x tile of the synthetic slides


def make_cohort(root, name='synthetic', dim=DIM, classes=('a', 'b'), seed=0, prefix='slide'):
    """Twelve slides of two classes, stored as images, with two folds; the cohort file's path.

    The 20x tiles lie on a grid of step ``STEP``; the cohort also has the inputs of the
    competitor methods, features of the 10x and 5x cells over that grid (the mean of the
    cells' tiles plus noise) and a 16 x 16 image per tile.
    """
    rng = np.random.default_rng(seed)
    for d in ('features', 'features_10x', 'features_5x', 'images_1.25x', 'images', 'splits'):
        (root / d).mkdir()
    rows = []
    side = SIZE // STEP
    for i in range(12):
        sid, label = f'{prefix}{i:02d}', i % 2
        n = int(rng.integers(40, 80))
        cells = rng.choice(side * side, n, replace=False)
        coords = np.stack([cells % side, cells // side], 1) * STEP
        coords = coords[np.lexsort((coords[:, 1], coords[:, 0]))]
        feats = rng.normal(size=(n, dim)).astype(np.float32)
        feats[: n // 4, 0] += 3.0 * (1 if label else -1)
        with h5py.File(root / 'features' / f'{sid}.h5', 'w') as f:
            f['features'] = feats
            f['coords'] = coords
            f['coords'].attrs.update({'level_dim': np.array([SIZE, SIZE]), 'patch_size_level0': STEP,
                                      'patch_size': 256, 'target_magnification': 20})
        for mag, factor in ((10, 2), (5, 4)):
            cells_, parent = coarser_grid(coords, STEP, factor)
            coarse = np.stack([feats[parent == m].mean(0) for m in range(len(cells_))])
            coarse += 0.5 * rng.normal(size=coarse.shape)
            with h5py.File(root / f'features_{mag}x' / f'{sid}.h5', 'w') as f:
                f['features'] = coarse.astype(np.float16)
                f['coords'] = cells_
                f['coords'].attrs.update({'patch_size_level0': STEP * factor, 'patch_size': 256,
                                          'target_magnification': mag})
        with h5py.File(root / 'images_1.25x' / f'{sid}.h5', 'w') as f:
            f['images'] = rng.integers(0, 255, size=(n, 16, 16, 3), dtype=np.uint8)
            f['coords'] = coords
        img = rng.integers(120, 255, size=(SIZE, SIZE, 3), dtype=np.uint8)
        Image.fromarray(img).save(root / 'images' / f'{sid}.png')
        rows.append({'slide_id': sid, 'label': label, 'case_id': f'case{i:02d}'})
    pd.DataFrame(rows).to_csv(root / 'labels.csv', index=False)
    ids = [r['slide_id'] for r in rows]
    for fold in range(2):
        test = ids[fold * 4: fold * 4 + 4]
        val = ids[8:10] if fold == 0 else ids[10:12]
        train = [s for s in ids if s not in test and s not in val]
        with open(root / 'splits' / f'splits_{fold}.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['train', 'val', 'test'])
            for j in range(len(train)):
                w.writerow([train[j], val[j] if j < len(val) else '', test[j] if j < len(test) else ''])
    (root / 'cohort.yaml').write_text(
        f'name: {name}\nclasses: [{", ".join(classes)}]\nlabels: labels.csv\nsplits: splits\n'
        f'folds: 2\nfeatures:\n  path: features/{{slide_id}}.h5\n  dim: {dim}\n'
        'slides:\n  image: images/{slide_id}.png\n'
        'baseline:\n  epochs: 3\n  patience: 1\n  stop_epoch: 0\n'
        'competitors:\n  features_10x: features_10x/{slide_id}.h5\n'
        '  features_5x: features_5x/{slide_id}.h5\n  images_1.25x: images_1.25x/{slide_id}.h5\n'
        '  hdmil:\n    mask_ratio: 0.5\n')
    return str(root / 'cohort.yaml')


@pytest.fixture(scope='module')
def cohort(tmp_path_factory):
    """Twelve slides of two classes, stored as images, with two folds."""
    return make_cohort(tmp_path_factory.mktemp('cohort'))


def test_train_evaluate_plot(cohort, tmp_path):
    out = str(tmp_path / 'outputs')
    common = ['--cohort', cohort, '--output-root', out, '--device', 'cpu']
    train_ixtli.main(common + ['--folds', '0-1', '--seed', '0', '--epochs', '2', '--k', '8',
                               '--k-min', '2', '--unet-arch', 'simple', '--thumbnail-size', '64',
                               '--grid-size', '32', '--workers', '2'])
    run = os.path.join(out, 'synthetic', 'ixtli_seed0')
    for fold in (0, 1):
        for name in ('unet', 'head'):
            assert os.path.exists(os.path.join(run, 'checkpoints', f'{name}_fold_{fold}.pt'))

    degradation.main(common + ['--classifier', 'ixtli_seed0', '--folds', '0-1',
                               '--budgets', '0,8,4', '--draws', '3'])

    # The head of CLAM-SB inside ixtli: CLAM's instance loss and dropout.
    train_ixtli.main(common + ['--folds', '0', '--seed', '0', '--epochs', '1', '--k', '8',
                               '--k-min', '2', '--unet-arch', 'simple', '--thumbnail-size', '64',
                               '--grid-size', '32', '--workers', '2', '--clustering', '0.43',
                               '--dropout', '0.25', '--run', 'ixtli_clam_head'])
    with open(os.path.join(out, 'synthetic', 'ixtli_clam_head', 'run.yaml')) as fh:
        settings = fh.read()
    assert 'clustering: 0.43' in settings and 'dropout: 0.25' in settings
    with open(os.path.join(run, 'run.yaml')) as fh:
        assert 'clustering' not in fh.read(), 'settings at their default are not recorded'
    degradation.main(common + ['--classifier', 'ixtli_clam_head', '--folds', '0',
                               '--budgets', '0,8', '--draws', '2', '--strategies', 'selector_sample'])

    # Without the Gumbel noise: the top k in training and validation, evaluated by the top k.
    train_ixtli.main(common + ['--folds', '0', '--seed', '0', '--epochs', '1', '--k', '8',
                               '--k-min', '2', '--unet-arch', 'simple', '--thumbnail-size', '64',
                               '--grid-size', '32', '--workers', '2', '--noise', 'none',
                               '--run', 'ixtli_no_noise'])
    with open(os.path.join(out, 'synthetic', 'ixtli_no_noise', 'run.yaml')) as fh:
        assert 'noise: none' in fh.read()
    degradation.main(common + ['--classifier', 'ixtli_no_noise', '--folds', '0',
                               '--budgets', '0,8', '--draws', '2', '--strategies', 'selector_topk'])

    # One drawn budget per slide with the alignment term, the target taken from that branch.
    train_ixtli.main(common + ['--folds', '0', '--seed', '0', '--epochs', '1', '--k', '8',
                               '--k-min', '2', '--unet-arch', 'simple', '--thumbnail-size', '64',
                               '--grid-size', '32', '--workers', '2', '--budgets', 'drawn',
                               '--run', 'ixtli_drawn_align'])
    with open(os.path.join(out, 'synthetic', 'ixtli_drawn_align', 'run.yaml')) as fh:
        settings = fh.read()
    assert 'budgets: drawn' in settings and 'attn_align: 1.0' in settings

    # Without a selector: the head trained on tiles drawn uniformly at random.
    train_ixtli.main(common + ['--folds', '0', '--seed', '0', '--epochs', '1', '--k', '8',
                               '--k-min', '2', '--thumbnail-size', '64', '--grid-size', '32',
                               '--workers', '2', '--selector', 'none', '--attn-align', '0',
                               '--run', 'ixtli_no_selector'])
    no_sel = os.path.join(out, 'synthetic', 'ixtli_no_selector')
    assert os.path.exists(os.path.join(no_sel, 'checkpoints', 'head_fold_0.pt'))
    assert not os.path.exists(os.path.join(no_sel, 'checkpoints', 'unet_fold_0.pt'))
    degradation.main(common + ['--classifier', 'ixtli_no_selector', '--folds', '0',
                               '--budgets', '0,8', '--draws', '2'])
    metrics = pd.read_csv(os.path.join(no_sel, 'evaluation', 'fold_0_metrics.csv'))
    assert 'random' in set(metrics.strategy) and 'selector_sample' not in set(metrics.strategy)
    metrics = pd.read_csv(os.path.join(run, 'evaluation', 'fold_0_metrics.csv'))
    assert set(metrics.strategy) == set(STRATEGIES)
    assert set(metrics.k) == {0, 8, 4}
    full = metrics[metrics.k == 0]
    assert full.auroc.nunique() == 1, 'every strategy keeps every tile at budget 0'
    preds = np.load(os.path.join(run, 'evaluation', 'predictions', 'fold_0_random.npz'))
    assert preds['probs'].shape == (3, 4, 3, 2)

    train_clam.main(common + ['--folds', '0-1', '--seed', '0', '--workers', '0'])
    degradation.main(common + ['--classifier', 'clam', '--folds', '0-1', '--budgets', '0,8,4',
                               '--draws', '3', '--strategies', 'random,attention_topk'])
    degradation.main(common + ['--classifier', 'clam', '--selector', 'ixtli_seed0',
                               '--folds', '0', '--budgets', '0,8', '--draws', '2',
                               '--strategies', 'selector_sample'])
    assert os.path.exists(os.path.join(out, 'synthetic', 'clam', 'evaluation_selector-ixtli_seed0',
                                       'fold_0_metrics.csv'))

    png = str(tmp_path / 'curves.png')
    plot_degradation.main(['--folds', '2', '--mark', '8', '--out', png,
                           '--curve', f'{run}/evaluation:selector_sample:ixtli',
                           '--curve', f'{out}/synthetic/clam/evaluation:random:random tiles',
                           '--reference', f'{out}/synthetic/clam/evaluation'])
    plot_training.main(['--run', run, '--out', str(tmp_path / 'training.png')])
    assert os.path.getsize(png) > 0

    registry = tmp_path / 'runs.yaml'
    registry.write_text(
        'folds: 2\nruns:\n'
        f'  - {{evaluation: {run}/evaluation, label: ixtli, cohort: synthetic, method: ixtli}}\n'
        f'  - {{evaluation: {out}/synthetic/clam/evaluation, label: CLAM-SB, cohort: synthetic, method: CLAM-SB}}\n'
        f'  - {{evaluation: {out}/synthetic/missing/evaluation, label: not run}}\n'
        'preset:\n'
        f'  - {{evaluation: {run}/evaluation, strategy: selector_sample}}\n')
    page = tmp_path / 'site' / 'index.html'
    site.main(['--registry', str(registry), '--out', str(page)])
    text = page.read_text()
    assert '"selector_sample"' in text and '__DATA__' not in text


@pytest.mark.parametrize('head', ['clam_mb', 'dsmil', 'acmil'])
def test_ixtli_with_other_heads(cohort, tmp_path, head):
    out = str(tmp_path / 'outputs')
    common = ['--cohort', cohort, '--output-root', out, '--device', 'cpu']
    extra = ['--clustering', '0.43', '--dropout', '0.25'] if head == 'clam_mb' else []
    train_ixtli.main(common + ['--folds', '0', '--seed', '0', '--epochs', '1', '--k', '8',
                               '--k-min', '2', '--unet-arch', 'simple', '--thumbnail-size', '64',
                               '--grid-size', '32', '--workers', '2', '--head', head,
                               '--run', f'ixtli_{head}'] + extra)
    run = os.path.join(out, 'synthetic', f'ixtli_{head}')
    with open(os.path.join(run, 'run.yaml')) as fh:
        assert f'head: {head}' in fh.read()
    degradation.main(common + ['--classifier', f'ixtli_{head}', '--folds', '0', '--budgets', '0,8,4',
                               '--draws', '2', '--strategies', 'selector_sample,attention_topk,random'])
    metrics = pd.read_csv(os.path.join(run, 'evaluation', 'fold_0_metrics.csv'))
    assert set(metrics.strategy) == {'selector_sample', 'attention_topk', 'random'}
    assert metrics[metrics.k == 0].auroc.nunique() == 1


@pytest.mark.parametrize('model', ['clam_mb', 'dsmil', 'acmil', 'transmil', 'dtfd_mil'])
def test_full_bag_baselines(cohort, tmp_path, model):
    out = str(tmp_path / 'outputs')
    common = ['--cohort', cohort, '--output-root', out, '--device', 'cpu']
    if model == 'clam_mb':
        train_clam.main(common + ['--model', 'clam_mb', '--folds', '0', '--seed', '0', '--workers', '0'])
        ckpt = 'clam_fold_0.pt'
    else:
        train_mil.main(common + ['--model', model, '--folds', '0', '--seed', '0', '--epochs', '3',
                                 '--workers', '0'])
        ckpt = 'model_fold_0.pt'
    run = os.path.join(out, 'synthetic', model)
    assert os.path.exists(os.path.join(run, 'checkpoints', ckpt))
    degradation.main(common + ['--classifier', model, '--folds', '0', '--budgets', '0,8,4',
                               '--draws', '2', '--strategies', 'random,attention_topk'])
    metrics = pd.read_csv(os.path.join(run, 'evaluation', 'fold_0_metrics.csv'))
    expected = {'random'} if model in ('transmil', 'dtfd_mil') else {'random', 'attention_topk'}
    assert set(metrics.strategy) == expected


def test_thumbnail_classifier(cohort, tmp_path):
    out = str(tmp_path / 'outputs')
    train_thumbnail.main(['--cohort', cohort, '--output-root', out, '--device', 'cpu',
                          '--folds', '0', '--seed', '0', '--epochs', '2', '--batch', '4',
                          '--thumbnail-size', '64'])
    ev = os.path.join(out, 'synthetic', 'thumbnail', 'evaluation')
    metrics = pd.read_csv(os.path.join(ev, 'fold_0_metrics.csv'))
    assert list(metrics.strategy) == ['thumbnail'] and list(metrics.k) == [0]
    preds = np.load(os.path.join(ev, 'predictions', 'fold_0_thumbnail.npz'))
    assert preds['probs'].shape == (1, 4, 1, 2)


@pytest.mark.parametrize('k', [4, 2])
def test_zoommil(cohort, tmp_path, k):
    from ixtli_experiments.competitors import zoommil
    out = str(tmp_path / 'outputs')
    common = ['--cohort', cohort, '--output-root', out, '--device', 'cpu']
    zoommil.main(['train'] + common + ['--folds', '0-1', '--seed', '0', '--epochs', '2', '--k', str(k),
                                       '--workers', '0'])
    run = os.path.join(out, 'synthetic', f'zoommil_k{k}')
    with open(os.path.join(run, 'run.yaml')) as fh:
        assert 'model: zoommil' in fh.read()
    assert os.path.exists(os.path.join(run, 'checkpoints', 'model_fold_1.pt'))
    zoommil.main(['evaluate'] + common + ['--run', f'zoommil_k{k}', '--folds', '0-1'])
    metrics = pd.read_csv(os.path.join(run, 'evaluation', 'fold_1_metrics.csv'))
    assert list(metrics.strategy) == ['zoommil'] and list(metrics.k) == [4 * k]
    assert {'auroc', 'auprc', 'accuracy', 'balanced_accuracy', 'f1_macro', 'auroc_std', 'draws',
            'slides'} <= set(metrics.columns)
    preds = np.load(os.path.join(run, 'evaluation', 'predictions', 'fold_0_zoommil.npz'))
    assert preds['probs'].shape == (1, 4, 1, 2)
    assert (preds['tiles_20x'] <= 4 * k).all() and (preds['tiles_5x'] > 0).all()
    with open(os.path.join(run, 'evaluation', 'evaluation.yaml')) as fh:
        assert 'encoder_passes' in fh.read()


def test_hdmil(cohort, tmp_path):
    from ixtli_experiments.competitors import hdmil
    out = str(tmp_path / 'outputs')
    common = ['--cohort', cohort, '--output-root', out, '--device', 'cpu']
    hdmil.main(['train'] + common + ['--folds', '0', '--seed', '0', '--dmin-epochs', '2',
                                     '--dmin-stop-epoch', '1', '--lipn-epochs', '2', '--workers', '0'])
    run = os.path.join(out, 'synthetic', 'hdmil')
    for name in ('dmin', 'lipn'):
        assert os.path.exists(os.path.join(run, 'checkpoints', f'{name}_fold_0.pt'))
        assert os.path.exists(os.path.join(run, f'history_{name}_fold_0.csv'))
    with open(os.path.join(run, 'run.yaml')) as fh:
        assert 'mask_ratio: 0.5' in fh.read(), 'the cohort file sets the keep rate'
    hdmil.main(['evaluate'] + common + ['--folds', '0', '--budgets', '0,16,4'])
    metrics = pd.read_csv(os.path.join(run, 'evaluation', 'fold_0_metrics.csv'))
    assert set(metrics.strategy) == {'hdmil_threshold', 'hdmil_topk'}
    assert sorted(metrics[metrics.strategy == 'hdmil_topk'].k) == [0, 4, 16]
    preds = np.load(os.path.join(run, 'evaluation', 'predictions', 'fold_0_hdmil_threshold.npz'))
    assert preds['probs'].shape == (1, 4, 1, 2)
    assert int(preds['budgets'][0]) == int(round(preds['kept'].mean()))
    assert (preds['kept'] <= preds['n_tiles']).all()
