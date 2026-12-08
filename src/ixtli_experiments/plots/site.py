"""A self-contained web page to explore the degradation curves of many runs.

The page plots any metric against the number of tiles encoded per slide, with a band over
the draws or over the folds. A curve is one evaluation with one tile-selection strategy; a
run evaluated with every tile also gives the pseudo-strategy ``every tile``, and a
classifier that reads no tile (strategy ``thumbnail``) and a competitor that sets its own
number of tiles (ZoomMIL, HDMIL's threshold, LRMIL) give one value each. These are drawn as
horizontal lines. The numbers are read from the evaluation directories at build time and
embedded in one HTML file, which opens from disk or from a static host
(``scripts/deploy_site.sh``).

Description of a curve
----------------------
A curve is described by seven components, the columns of the table of plotted curves and
the first fields of the query that finds curves:

- aggregation: how the MIL model combines the tiles (``AGGREGATIONS``), from the head of an
  ixtli run or the model of a full-bag run. The gated attention head with an instance loss
  is CLAM-SB's, and CLAM-SB without it (bag weight 1) is ABMIL.
- training: the tiles the model is trained on (``TRAINING``): those of the selector, random
  tiles (an ixtli run with ``selector: none``), every tile (a full-bag run) or none (a
  classifier that reads the thumbnail).
- tile scores and rule: how the strategy chooses the tiles (``TILES``).
- cohort and encoder, from the registry.
- variant: the name of the model, followed by the ``variant`` of the registry, what changes
  from the model's recipe, when something does (``ABMIL, dropout 0.25``). The canonical
  curve, set by ``canonical`` in the registry, has the variant ``ixtli``.

The legend of the plot names the components that differ among the plotted curves, and the
line above the plot the components common to all of them. A search lists the curves that
meet conditions on the components, the experiment type, the selector run of the evaluation
and the settings recorded in the ``run.yaml`` of the run, and the views, sets of curves
defined in the registry, that hold such a curve.

Model figures
-------------
The eye button of a row of the table draws, at the end of the page, two figures of the
curve's model, at inference and in training, in the style of the architecture figures of
the paper. Both come from one template: each part of the model has a slot at a fixed place,
the curve fills it from its components and settings (``DIAGRAM`` adds the settings it needs
beyond the fields), and a part that does not apply is a faint outline. The slots whose
content differs from the canonical curve are purple, and the caption of each figure lists
the components and settings that differ in it. The figures show one example slide, whose
images (data URIs) and tile positions are read from ``site_assets.json`` next to this
module; the classifier is labelled with the classes of the cohort file
``<cohorts>/<cohort directory>/cohort.yaml``, or of another run of the same registry cohort.

Registry
--------
The runs shown are listed in YAML registries (``site/runs.yaml``); several can be given.
Paths may contain environment variables. A run not yet evaluated is left out, and one whose
folds are not all present is left out and named on the page::

    folds: 10
    canonical: {run: ixtli_seed32, strategy: selector_sample}   # the curve named ixtli
    runs:
      - evaluation: ${IXTLI_OUTPUT}/tcga_brca_er/ixtli_seed32/evaluation
        label: ixtli              # label and method name the run in the registry
        cohort: TCGA-BRCA ER
        encoder: CONCH v1.5
        method: ixtli
        variant: ''               # what changes from the recipe of the model
        type: Reference           # experiment type
    preset:                       # what the page shows when it opens
      - {evaluation: ..., strategy: selector_sample, colour: '#ff6b8a', width: 4}
      - {evaluation: ..., strategy: random, kind: baseline}   # the every-tile line
      - {evaluation: ..., strategy: random, band: false}      # drawn without its band
    views:                        # suggested sets of curves
      - name: ixtli against ABMIL
        type: Main comparison     # heading under which the view is listed
        cohorts: [tcga_brca_er, tcga_rcc]   # optional: one view per cohort directory
        curves:                   # listed like the preset; {cohort} is the cohort directory
          - {evaluation: '.../{cohort}/ixtli_seed32/evaluation', strategy: selector_sample}
          - {evaluation: '.../{cohort}/abmil_nodropout/evaluation', kind: baseline}

``canonical`` names a run directory and a strategy: the curve of that strategy in the run's
own evaluation, in every cohort and with every encoder, is the canonical one. The last
registry that sets it decides. A curve of a view whose evaluation is not shown, or lacks
the strategy, is dropped; a view is dropped when its first curve is, or when fewer than two
curves remain.

Evaluations written by earlier versions of the evaluation (columns ``auc``, ``auprc`` and
``auc_std``; strategies ``unet_sample``, ``attn`` and so on) are read as well, with their
AUROC and AUPRC. An evaluation without ``run.yaml`` has ``n/a`` for the aggregation, the
training and the settings, and its registry ``variant`` for the variant.

Usage::

    ixtli-site --registry site/runs.yaml --out /path/to/site/index.html
"""
import argparse
import glob
import json
import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from ixtli_experiments.evaluate.strategies import STRATEGIES

NA = 'n/a'
NONE = '—'
# Selection scores and sampling of each strategy, and the name of the pair in the legend; in
# the order the page lists the strategies. The same names as the table of experiments
# (scripts/results_table.py).
TILES = {
    'selector_sample': ('score map s of the U-Net', 'weighted sampling', 'U-Net score map, weighted sampling'),
    'selector_topk': ('score map s of the U-Net', 'top k', 'U-Net score map, top k'),
    'attention_sample': ('attention a of the MIL head, every tile encoded', 'weighted sampling',
                         'attention a, weighted sampling'),
    'attention_topk': ('attention a of the MIL head, every tile encoded', 'top k', 'attention a, top k'),
    'hema_sample': ('haematoxylin density of the thumbnail', 'weighted sampling', 'haematoxylin, weighted sampling'),
    'hema_topk': ('haematoxylin density of the thumbnail', 'top k', 'haematoxylin, top k'),
    'grid': ('none', 'regular grid', 'regular grid'),
    'random': ('none', 'uniform sampling', 'uniform sampling'),
    'every_tile': (NONE, 'every tile', 'every tile'),
    'thumbnail': (NONE, 'no tiles', 'no tiles'),
    'zoommil': ('attention of ZoomMIL at 5x, then at 10x', 'top k at 5x and at 10x',
                'ZoomMIL attention, top k at 5x and at 10x'),
    'hdmil_threshold': ('score of LIPN on the 1.25x view of each tile', 'tiles over its threshold',
                        'LIPN score, tiles over its threshold'),
    'hdmil_topk': ('score of LIPN on the 1.25x view of each tile', 'top k', 'LIPN score, top k'),
    'lrmil_5x': (NONE, 'every tile at 5x', 'every tile at 5x'),
    'lrmil_10x': (NONE, 'every tile at 10x', 'every tile at 10x'),
}
# Strategies with one value, stored at k = 0 and drawn as horizontal lines: classifiers that
# read no tile, and competitors that set their own number of tiles (ZoomMIL reads 4k tiles at
# 10x and at 20x, HDMIL the tiles over its threshold, LRMIL every tile at 5x or 10x).
LEVELS = ('thumbnail', 'zoommil', 'hdmil_threshold', 'lrmil_5x', 'lrmil_10x')
# Strategies of the competitors drawn over the budgets: HDMIL's k tiles of highest LIPN score.
COMPETITOR_CURVES = ('hdmil_topk',)
EVERY_TILE = 'every_tile'
# How each model combines the tiles, and the model's name.
AGGREGATIONS = {
    'abmil': ('gated attention, weighted average', 'ABMIL'),
    'clam_sb': ('gated attention, weighted average', 'CLAM-SB'),
    'clam_mb': ('gated attention per class, weighted average per class', 'CLAM-MB'),
    'dsmil': ('attention to the critical tile, weighted average', 'DSMIL'),
    'acmil': ('gated attention in 5 branches, weighted average', 'ACMIL'),
    'transmil': ('transformer with class token', 'TransMIL'),
    'dtfd_mil': ('gated attention in 4 pseudo-bags, two tiers', 'DTFD-MIL'),
    'thumbnail': ('none: CNN on the thumbnail', 'CNN'),
    'zoommil': ('gated attention at each magnification, sum of the three', 'ZoomMIL'),
    'hdmil': ('gated attention per class on the kept tiles, KAN classifiers', 'HDMIL'),
    'lrmil': ('attention, weighted average', 'LRMIL'),
}
# Aggregation of a run that pools with the selector scores (--pool selector).
SCORE_POOLING = 'weighted average by the score map s, no attention'
# Names of the networks of the thumbnail classifier.
ARCHS = {'resnet18': 'ResNet-18', 'resnet34': 'ResNet-34', 'resnet50': 'ResNet-50'}
# Tiles each kind of run is trained on, and the phrase of the legend.
TRAINING = {
    'ixtli': ('together with the U-Net', 'trained together with the U-Net'),
    'random': ('random tiles, no U-Net', 'trained on random tiles, no U-Net'),
    'baseline': ('every tile', 'trained on every tile'),
    'thumbnail': ('thumbnail only', 'trained on the thumbnail'),
    'zoommil': ('together with its selection', 'trained together with its selection'),
    'hdmil': ('every tile, then its 1.25x selector distilled',
              'trained on every tile, then its 1.25x selector distilled'),
    'lrmil': ('every tile at 5x or 10x, distilled from a 20x teacher',
              'trained on every tile at 5x or 10x, distilled from a 20x teacher'),
}
METRICS = {'auroc': 'AUROC', 'auprc': 'AUPRC', 'balanced_accuracy': 'Balanced accuracy',
           'f1_macro': 'Macro F1', 'accuracy': 'Accuracy'}
# Column and strategy names of evaluations written before this package.
LEGACY_COLUMNS = {'auc': 'auroc', 'auc_std': 'auroc_std'}
LEGACY_STRATEGIES = {'unet_sample': 'selector_sample', 'unet': 'selector_topk',
                     'attn_sample': 'attention_sample', 'attn': 'attention_topk',
                     'hema': 'hema_topk', 'hema_sample': 'hema_sample', 'grid': 'grid',
                     'random': 'random'}

# Fields of a curve, in the order of the field menu of the page: the components of the
# description, then the experiment type, the selector run and the settings of the run.
FIELDS = {
    'aggregation': 'Aggregation', 'training': 'Training', 'cohort': 'Cohort',
    'encoder': 'Encoder', 'scores': 'Selection scores', 'rule': 'Sampling', 'variant': 'Variant',
    'type': 'Experiment type', 'selector_run': 'Selector run',
    'attn_align': 'Alignment λ', 'sample_temperature': 'Sampling T',
    'tau': 'τ start', 'budgets': 'Branches', 'top': 'Top branch', 'pool': 'Weighted average by',
    'relaxed_topk': 'Relaxed top-k', 'k': 'k', 'k_min': 'k_min',
    'k_max': 'k_max', 'selector': 'Scores predicted by', 'thumbnail_size': 'Thumbnail px',
    'clustering': 'Instance loss ratio', 'dropout': 'Dropout',
}
REGISTRY_FIELDS = ('cohort', 'type', 'encoder')
# Fields that depend on the strategy, set for each curve.
CURVE_FIELDS = ('scores', 'rule', 'variant')
# Settings of each kind of run, with the trainer default taken when run.yaml lacks the
# setting; a setting without a default is n/a when it is missing.
SETTINGS = {
    'ixtli': {'attn_align': 1.0, 'sample_temperature': 1.0, 'tau': 0.3, 'budgets': 'sandwich',
              'top': 'all', 'pool': 'attention', 'k': 64, 'k_min': 4, 'k_max': None,
              'selector': 'unet', 'thumbnail_size': 1024, 'clustering': 0, 'dropout': 0},
    'baseline': dict.fromkeys(('dropout',), NA),
    'thumbnail': dict.fromkeys(('thumbnail_size',), NA),
}
BASELINES = ('clam_sb', 'clam_mb', 'dsmil', 'acmil', 'transmil', 'dtfd_mil')
COMPETITORS = ('zoommil', 'hdmil', 'lrmil')
# Settings drawn by the model figures of the page beyond the fields, with the trainer default
# taken when run.yaml lacks the setting: the selector's, the recipe of a full-bag model's
# paper (CLAM is trained with Adam) and the thumbnail classifier's.
DIAGRAM = {'ixtli': {'grid_size': 336, 'tau_final': 0.03, 'unet_arch': 'resnet34'},
           'baseline': {'optimizer': 'adam', 'lr': None, 'betas': None, 'weight_decay': None,
                        'schedule': None, 'min_lr': None, 'milestones': None, 'gamma': None,
                        'clip': None, 'epochs': None, 'patience': None, 'stop_epoch': None,
                        'k_sample': None},
           'thumbnail': {'arch': None, 'lr': None, 'batch': None, 'epochs': None, 'patience': None}}
# Settings of the evaluation drawn by the model figures: the thumbnail and grid of the scores.
VIEW = ('thumbnail_size', 'grid_size')
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'site_assets.json')
# Bag weight of CLAM when run.yaml lacks it (ixtli_experiments.train.clam); the instance loss has the rest.
CLAM_BAG_WEIGHT = 0.7
# Names shown for the values of some settings.
VALUES = {'top': {'all': 'whole bag', 'max': 'k_max tiles'},
          'budgets': {'sandwich': 'three branches', 'drawn': 'one branch, drawn k', 'fixed': 'one branch, k'},
          'pool': {'attention': 'attention a', 'selector': 'score map s'},
          'selector': {'unet': 'U-Net', 'none': NONE}}
RELAXED_TOPK = {('soft', 'closed'): 'closed-form soft top-k', ('soft', 'sinkhorn'): 'Sinkhorn soft top-k',
                ('st', 'closed'): 'straight-through', ('st', 'sinkhorn'): 'straight-through'}
SELECTOR_PREFIX = 'evaluation_selector-'


def selector_name(run):
    """Name shown for the ixtli run whose selector a baseline is evaluated with.

    Every run has the same seed, so the run directory's seed suffix is left out, and the
    sampling temperature of the two reference runs is named.
    """
    base = re.sub(r'_seed\d+$', '', run)
    return {'ixtli': 'ixtli, T = 1', 'ixtli_temp05': 'ixtli, T = 0.5'}.get(base, base)


def read_folds(directory, folds):
    """Metrics of every fold of an evaluation, in this package's names, or None."""
    files = sorted(glob.glob(os.path.join(directory, 'fold_*_metrics.csv')))
    if len(files) < folds:
        return None
    frames = []
    for f in files:
        df = pd.read_csv(f).rename(columns=LEGACY_COLUMNS)
        if 'k' not in df.columns:
            return None
        df['strategy'] = df['strategy'].map(lambda s: LEGACY_STRATEGIES.get(s, s))
        frames.append(df.assign(fold=int(os.path.basename(f).split('_')[1])))
    df = pd.concat(frames)
    df = df[df['strategy'].isin(list(STRATEGIES) + list(LEVELS) + list(COMPETITOR_CURVES))]
    return df.assign(k=df['k'].where(~df['strategy'].isin(LEVELS), 0))


def show(field, value):
    """Text shown for the value of a setting."""
    if value is None:
        return 'unset'
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f'{value:g}'
    return VALUES.get(field, {}).get(value, str(value))


def model_of(run):
    """Kind, aggregation and name of the model of a run.

    Parameters
    ----------
    run : dict
        Content of the ``run.yaml`` of the run.

    Returns
    -------
    kind : str or None
        ``ixtli``, ``baseline`` (a full-bag MIL model), ``thumbnail`` or the name of a
        competitor (``zoommil``, ``hdmil``, ``lrmil``).
    aggregation : str or None
        Key of ``AGGREGATIONS``. The head of an ixtli run is the gated attention of ABMIL
        unless ``head`` names another; with an instance loss (``clustering`` > 0) it is
        CLAM-SB's. A full-bag CLAM-SB without the instance loss (bag weight 1) is ABMIL.
    name : str or None
        Name of the model; the thumbnail classifier is named by its network.
    """
    model = run.get('model')
    if model == 'ixtli':
        key = run.get('head') or 'abmil'
        if key == 'abmil' and float(run.get('clustering') or 0) > 0:
            key = 'clam_sb'
        kind = 'ixtli'
    elif model in BASELINES:
        key = model
        if key == 'clam_sb' and float(run.get('bag_weight', CLAM_BAG_WEIGHT)) >= 1:
            key = 'abmil'
        kind = 'baseline'
    elif model == 'thumbnail':
        return 'thumbnail', 'thumbnail', ARCHS.get(run.get('arch'), AGGREGATIONS['thumbnail'][1])
    elif model in COMPETITORS:
        return model, model, AGGREGATIONS[model][1]
    else:
        return None, None, None
    return kind, key, AGGREGATIONS.get(key, (key, key))[1]


def selector_dir(path, evaluation):
    """Run directory of the selector of an evaluation named ``evaluation_selector-<run>``.

    It is the run of that name in the same cohort directory, unless the evaluation records the
    checkpoints of a selector of another cohort directory (``selector`` in its
    ``evaluation.yaml``, ``<run>/checkpoints/unet_fold_{fold}.pt``); then it is that run.
    """
    cohort_dir = os.path.dirname(os.path.dirname(path))
    same = os.path.join(cohort_dir, os.path.basename(path)[len(SELECTOR_PREFIX):])
    weights = str(evaluation.get('selector') or '')
    run = os.path.dirname(os.path.dirname(weights))
    if weights and os.path.basename(os.path.dirname(run)) != os.path.basename(cohort_dir):
        return run
    return same


def describe(entry, cohorts=None):
    """Fields of the run of a registry entry, the name of its model and its diagram settings.

    The settings are read from ``run.yaml`` in the parent directory of the evaluation. A
    setting missing from the file takes the trainer default, and a setting that does not
    apply to the kind of run is ``n/a``. The selector run is the name after
    ``evaluation_selector-`` in the evaluation directory, followed by the cohort it was trained
    on when that is another one (``cohorts`` names the cohort directories), or ``own``.

    Returns
    -------
    fields : dict
        Value of every field of ``FIELDS`` that does not depend on the strategy.
    name : str or None
        Name of the model, None when the run has no ``run.yaml``.
    extra : dict
        Key of the aggregation (``model``), the settings of ``DIAGRAM``, as ``view`` the
        settings ``VIEW`` of the evaluation's ``evaluation.yaml`` and, for an evaluation with
        another run's selector, the id of that run's own evaluation (``selector_id``).
    """
    run, evaluation = ({}, {})
    for out, path in ((run, os.path.join(os.path.dirname(entry['evaluation']), 'run.yaml')),
                      (evaluation, os.path.join(entry['evaluation'], 'evaluation.yaml'))):
        if os.path.exists(path):
            with open(path) as fh:
                out.update(yaml.safe_load(fh) or {})
    kind, key, name = model_of(run)
    defaults = SETTINGS.get(kind, {})
    extra = {'model': key, **{k: run.get(k, v) for k, v in DIAGRAM.get(kind, {}).items()},
             'view': {k: evaluation[k] for k in VIEW if k in evaluation}}
    out = {f: str(entry[f]) for f in REGISTRY_FIELDS}
    out['aggregation'] = (SCORE_POOLING if kind == 'ixtli' and run.get('pool') == 'selector'
                          else AGGREGATIONS.get(key, (key or NA,))[0])
    if kind == 'ixtli':
        out['relaxed_topk'] = RELAXED_TOPK[(run.get('relaxation', 'soft'), run.get('topk', 'closed'))]
        if run.get('selector') == 'none':
            kind = 'random'
    if kind == 'baseline' and key in ('abmil', 'clam_sb', 'clam_mb'):
        # CLAM mixes the losses as bag_weight * bag + (1 - bag_weight) * instance: the ratio
        # makes it comparable with the instance loss weight of ixtli.
        bag = float(run.get('bag_weight', CLAM_BAG_WEIGHT))
        extra['bag_weight'] = bag
        out['clustering'] = show('clustering', round((1 - bag) / bag, 2))
    out['training'] = TRAINING[kind][0] if kind else NA
    out['selector_run'] = 'own'
    if os.path.basename(entry['evaluation']).startswith(SELECTOR_PREFIX):
        sel = selector_dir(entry['evaluation'], evaluation)
        out['selector_run'] = selector_name(os.path.basename(sel))
        other = os.path.basename(os.path.dirname(sel))
        if other != os.path.basename(os.path.dirname(os.path.dirname(entry['evaluation']))):
            out['selector_run'] += f', trained on {(cohorts or {}).get(other, other)}'
        extra['selector_id'] = run_id(os.path.join(sel, 'evaluation'))
    for f in FIELDS:
        if f in out or f in CURVE_FIELDS:
            continue
        value = run.get(f, defaults[f]) if f in defaults else NA
        if f == 'k_max' and value is None:
            value = run.get('k', defaults['k'])
        out[f] = NA if value == NA else show(f, value)
    return out, name, extra


def classes_of(cohorts, name):
    """Class names of the cohort file ``<cohorts>/<name>/cohort.yaml``, or None."""
    path = os.path.join(cohorts, name, 'cohort.yaml')
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        classes = (yaml.safe_load(fh) or {}).get('classes')
    return [str(c) for c in classes] if classes else None


def cohorts_dir(path=None):
    """Directory of the cohort files: ``path``, else the ``cohorts`` directory of the
    repository that holds this module, else ``cohorts`` under the working directory."""
    if path:
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.normpath(os.path.join(here, '..', '..', '..', 'cohorts'))
    return repo if os.path.isdir(repo) else os.path.abspath('cohorts')


def variant(name, change):
    """Variant of a run: the model's name and what changes from its recipe."""
    return ', '.join(str(x) for x in (name, change) if x) or NONE


def is_canonical(path, strategy, canonical):
    """Whether a curve is the canonical one.

    Parameters
    ----------
    path : str
        Evaluation directory of the curve.
    strategy : str
        Strategy of the curve.
    canonical : dict or None
        ``run`` (name of a run directory) and ``strategy``, from the registry.
    """
    return (bool(canonical) and strategy == canonical.get('strategy')
            and not os.path.basename(path).startswith(SELECTOR_PREFIX)
            and os.path.basename(os.path.dirname(path)) == str(canonical.get('run')))


def curves(df, metrics):
    """One record per strategy: budgets and, per metric, fold means and spreads.

    A run evaluated with every tile (k = 0) also gives an ``every_tile`` record with that
    value alone; at k = 0 all strategies of a run agree.
    """
    out = []
    order = {s: i for i, s in enumerate(TILES)}
    groups = sorted(df.groupby('strategy'), key=lambda g: order.get(g[0], len(order)))
    for strategy, sub in groups:
        g = sub.groupby('k')
        # Every tile first, then decreasing budgets, the order the reversed axis draws.
        ks = sorted(g.groups, key=lambda k: (k != 0, -k))
        rec = {'strategy': strategy, 'kind': 'level' if strategy in LEVELS else 'curve',
               'k': [int(k) for k in ks], 'metrics': {}}
        for m in metrics:
            mean, sd = g[m].mean(), g[m].std(ddof=0)
            rec['metrics'][m] = {'mean': [float(mean[k]) for k in ks],
                                 'folds': [0.0 if k == 0 else float(sd[k]) for k in ks]}
        if 'auroc_std' in df.columns and 'auroc' in rec['metrics']:
            draws = g['auroc_std'].mean()
            rec['metrics']['auroc']['draws'] = [0.0 if k == 0 else float(draws[k]) for k in ks]
            # Spread of one draw on one fold: the variance between folds plus the mean variance
            # between the draws of a fold (law of total variance).
            within = (sub['auroc_std'] ** 2).groupby(sub['k']).mean()
            folds = rec['metrics']['auroc']['folds']
            rec['metrics']['auroc']['total'] = [
                0.0 if k == 0 else float(np.sqrt(f ** 2 + within[k])) for k, f in zip(ks, folds)]
        out.append(rec)
    full = next((r for r in out if r['kind'] == 'curve' and 0 in r['k']), None)
    if full is not None:
        i = full['k'].index(0)
        out.append({'strategy': EVERY_TILE, 'kind': 'all', 'k': [0],
                    'metrics': {m: {key: [v[i]] for key, v in s.items()}
                                for m, s in full['metrics'].items()}})
    return out


def run_id(path):
    """Short name of an evaluation: its path under the output root, when it lies there."""
    root = os.environ.get('IXTLI_OUTPUT')
    if root and path.startswith(os.path.normpath(root) + os.sep):
        return os.path.relpath(path, os.path.normpath(root))
    return path


def own_evaluation(path):
    """The run's own evaluation for an evaluation with another run's selector, else None."""
    if os.path.basename(path).startswith(SELECTOR_PREFIX):
        return os.path.join(os.path.dirname(path), 'evaluation')
    return None


def listed(p, cohort=None):
    """Evaluation, strategy and drawing of a curve listed by the preset or by a view.

    ``{cohort}`` in the evaluation path stands for ``cohort``, and ``kind: baseline`` names
    the every-tile line of the evaluation.
    """
    path = p['evaluation'] if cohort is None else p['evaluation'].replace('{cohort}', cohort)
    colour = p.get('colour')
    return {'path': os.path.normpath(os.path.expandvars(path)),
            'strategy': EVERY_TILE if p.get('kind') == 'baseline' else p['strategy'],
            'colour': str(colour).lower() if colour else None, 'width': p.get('width'),
            'band': p.get('band', True)}


def curve_id(p, full):
    """Id of a listed curve, its run and strategy.

    The every-tile line of an evaluation with another run's selector is the one of the
    run's own evaluation when that evaluation is shown (``full``).
    """
    path = p['path']
    if p['strategy'] == EVERY_TILE and own_evaluation(path) in full:
        path = own_evaluation(path)
    return f"{run_id(path)}:{p['strategy']}"


def resolve(view, shown, full):
    """A view with the ids of its curves shown on the page, or None.

    Parameters
    ----------
    view : dict
        Name, type and listed curves of the view.
    shown : dict
        Fields of the run of every curve on the page, by curve id.
    full : set
        Evaluations whose every-tile line is on the page.

    Returns
    -------
    dict or None
        Name, type, cohort and encoder of the view, its curves (id, colour, width, band)
        and the number of curves it lists; None when its first curve is not shown or fewer
        than two of its curves are. The cohort and encoder are those of the curves shown.
    """
    out, ids = [], [curve_id(p, full) for p in view['curves']]
    for p, i in zip(view['curves'], ids):
        if i in shown and all(c['id'] != i for c in out):
            out.append({'id': i, 'colour': p['colour'], 'width': p['width'], 'band': p['band']})
    if not ids or ids[0] not in shown or len(out) < 2:
        return None
    cohort, encoder = (', '.join(dict.fromkeys(shown[c['id']][f] for c in out))
                       for f in ('cohort', 'encoder'))
    return {'name': view['name'], 'type': view['type'], 'cohort': cohort, 'encoder': encoder,
            'curves': out, 'listed': len(dict.fromkeys(ids))}


def collect(registries, cohorts=None):
    """Runs, curves, incomplete runs, preset curves, views and number of folds of the registries.

    A run is named by ``run_id`` and a curve by its run and strategy. The every-tile curve
    of an evaluation with another run's selector repeats the one of the run's own
    evaluation, and is left out when that evaluation is shown. A view with ``cohorts`` is
    listed once per cohort directory. Each curve gets its variant, ``ixtli`` for the
    canonical curve, and the canonical curve the flag ``canonical``. Each run gets the
    class names of its cohort directory (the parent of the run directory) from the cohort
    files under ``cohorts`` (``cohorts_dir``), or those of another run of the same registry
    cohort.
    """
    cohorts = cohorts_dir(cohorts)
    runs, data, skipped, preset, views, folds, canonical = [], [], [], [], [], 10, None
    regs = []
    for path in registries:
        with open(path) as fh:
            regs.append(yaml.safe_load(fh) or {})
    # Registry name of each cohort directory, for the selectors trained on another cohort.
    names = {os.path.basename(os.path.dirname(os.path.dirname(os.path.expandvars(e['evaluation'])))): e.get('cohort')
             for reg in regs for e in reg.get('runs') or [] if e.get('cohort')}
    for reg in regs:
        folds = int(reg.get('folds', folds))
        canonical = reg.get('canonical', canonical)
        for entry in reg.get('runs') or []:
            entry = {**entry, 'evaluation': os.path.normpath(os.path.expandvars(entry['evaluation']))}
            for f in ('label', 'variant') + REGISTRY_FIELDS:
                entry[f] = entry.get(f) or ''
            if any(r['path'] == entry['evaluation'] for r in runs):
                continue
            if not glob.glob(os.path.join(entry['evaluation'], 'fold_*_metrics.csv')):
                continue
            f, name, extra = describe(entry, names)
            cohort_dir = os.path.basename(os.path.dirname(os.path.dirname(entry['evaluation'])))
            extra['classes'] = classes_of(cohorts, cohort_dir)
            df = read_folds(entry['evaluation'], folds)
            if df is None:
                skipped.append(f"{variant(name, entry['variant'])} · {f['training']} "
                               f"({f['cohort']}, {f['encoder']})")
                continue
            recs = curves(df, [m for m in METRICS if m in df.columns])
            for r in recs:
                r['run'] = len(runs)
            runs.append({'id': run_id(entry['evaluation']), 'path': entry['evaluation'], 'f': f,
                         'x': extra, 'variant': variant(name, entry['variant'])})
            data += recs
        preset += [listed(p) for p in reg.get('preset') or []]
        for v in reg.get('views') or []:
            for cohort in v.get('cohorts') or [None]:
                views.append({'name': str(v['name']), 'type': str(v.get('type', '')),
                              'curves': [listed(p, cohort) for p in v.get('curves') or []]})
    known = {}
    for r in runs:
        if r['x']['classes']:
            known.setdefault(r['f']['cohort'], r['x']['classes'])
    for r in runs:
        r['x']['classes'] = r['x']['classes'] or known.get(r['f']['cohort'])
    full = {runs[d['run']]['path'] for d in data if d['strategy'] == EVERY_TILE}
    data = [d for d in data if d['strategy'] != EVERY_TILE
            or own_evaluation(runs[d['run']]['path']) not in full]
    for d in data:
        r = runs[d['run']]
        d['variant'] = r['variant']
        if is_canonical(r['path'], d['strategy'], canonical):
            d['variant'], d['canonical'] = 'ixtli', True
    preset = [{'id': curve_id(p, full), 'colour': p['colour'], 'width': p['width'],
               'band': p['band']} for p in preset]
    shown = {f"{runs[d['run']]['id']}:{d['strategy']}": runs[d['run']]['f'] for d in data}
    views = [v for v in (resolve(v, shown, full) for v in views) if v]
    for r in runs:
        del r['path'], r['variant']
    return runs, data, skipped, preset, views, folds


def as_script(obj):
    """JSON text of ``obj`` that can be placed inside a script element."""
    return json.dumps(obj).replace('</', '<\\/')


def main(argv=None):
    p = argparse.ArgumentParser(prog='ixtli-site', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--registry', action='append', required=True, help='YAML registry; repeat for several')
    p.add_argument('--title', default='ixtli: degradation curves')
    p.add_argument('--out', required=True, help='HTML file to write')
    p.add_argument('--cohorts', default=None,
                   help="directory of the cohort files, for the class names; the repository's by default")
    args = p.parse_args(argv)

    runs, data, skipped, preset, views, folds = collect(args.registry, args.cohorts)
    assets = {}
    if os.path.exists(ASSETS):
        with open(ASSETS) as fh:
            assets = json.load(fh)
    template = open(os.path.join(os.path.dirname(__file__), 'site.html')).read()
    page = (template.replace('__TITLE__', args.title)
                    .replace('__BUILT__', datetime.now().strftime('%d %b %Y %H:%M'))
                    .replace('__FOLDS__', str(folds))
                    .replace('__METRICS__', as_script(METRICS))
                    .replace('__FIELDS__', as_script(list(FIELDS.items())))
                    .replace('__TILES__', as_script(TILES))
                    .replace('__TRAINING__', as_script(dict(TRAINING.values())))
                    .replace('__PRESET__', as_script(preset))
                    .replace('__VIEWS__', as_script(views))
                    .replace('__SKIPPED__', as_script(skipped))
                    .replace('__RUNS__', as_script(runs))
                    .replace('__DATA__', as_script(data))
                    .replace('__ASSETS__', as_script(assets)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        fh.write(page)
    print(f'{len(runs)} runs, {len(data)} curves, {len(views)} views -> {args.out}')
    if skipped:
        print('left out (incomplete): ' + '; '.join(skipped))


if __name__ == '__main__':
    main()
