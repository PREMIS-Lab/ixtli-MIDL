"""One row per experiment: the components and settings of a run and its test AUROC per budget.

An experiment is one run evaluated with one way of choosing tiles on the test partition of
every fold. The settings come from the run's ``run.yaml`` (trainer defaults fill the settings a
run does not record), the cohort and the encoder from the run's directory, and the results from
the evaluation directories (``evaluation`` and ``evaluation_selector-<run>``): the AUROC averaged
over the draws of each fold and then over the folds, one column per budget (``auroc_all`` keeps
every tile). Only evaluations with every fold are written.

The columns follow the modules of the model: the tile selection (thumbnail, U-Net, score map,
the scores the tiles are chosen from at test time, the sampling and its temperature), the MIL
head and its aggregation, the training (how the head was trained, the branches, the relaxed top-k, the alignment,
the losses and the optimiser) and the results. The tile magnification is 20x, 5x for the runs of
``<cohort>_5x`` (every tile at 5x), and the path of the competitors ZoomMIL (5x → 10x → 20x)
and HDMIL (1.25x views → 20x); the students of LRMIL read every tile at 5x or 10x. HDMIL's own rule keeps the tiles over its threshold, a number set
per slide: its AUROC has its own column, next to the mean number of tiles kept. Rows are ordered
by cohort and encoder, then by MIL head and by AUROC at 64 tiles. Each experiment has a number, kept across builds in the file
given by ``--ids`` (``<root>/experiment_ids.csv``): an experiment keeps its number when the table
is built again, and a new experiment takes the next free one.

``--html`` also writes a viewer of the table (``src/ixtli/plots/results.html``): the rows grouped
by cohort, encoder and MIL head, all collapsible, every column sortable and filterable, the
column names and the groups of the rows in view kept on screen, and the best value of each
cohort and encoder in every AUROC column marked. The rows of the
combination named by the registry's ``canonical`` key carry the ixtli mark.

Usage::

    python scripts/results_table.py --root /path/to/outputs --registry site/runs.yaml \\
        --out results_table.csv --html results.html
"""
import argparse
import glob
import json
import os

import pandas as pd
import yaml

ENCODERS = {'hoptimus0': 'H-optimus-0', 'virchow2': 'Virchow2'}
# Cohorts in the order of the table.
COHORTS = {'tcga_brca_er': 'TCGA-BRCA ER', 'ubc_ocean': 'UBC-OCEAN',
           'tcga_rcc': 'TCGA-RCC', 'camelyon17': 'CAMELYON17'}
ENCODER_ORDER = ['CONCH v1.5', 'H-optimus-0', 'Virchow2']
MODELS = {'clam_sb': 'CLAM-SB', 'clam_mb': 'CLAM-MB', 'dsmil': 'DSMIL', 'acmil': 'ACMIL',
          'transmil': 'TransMIL', 'dtfd_mil': 'DTFD-MIL'}
HEADS = {'abmil': 'ABMIL gated', 'clam_mb': 'CLAM-MB', 'dsmil': 'DSMIL', 'acmil': 'ACMIL'}
THUMBNAIL_CNN = 'none: ResNet-34 on the thumbnail'
HEAD_ORDER = ['ABMIL gated', 'CLAM-SB', 'CLAM-MB', 'DSMIL', 'ACMIL', 'TransMIL', 'DTFD-MIL', 'ZoomMIL', 'HDMIL',
              'LRMIL', THUMBNAIL_CNN]
# Cohort directories of runs on coarser tiles: <cohort>_5x holds the runs on the 5x tiles.
MAGNIFICATIONS = {'5x': '5x'}
OPTIMIZERS = {'adam': 'Adam', 'adamw': 'AdamW', 'lookahead_radam': 'Lookahead RAdam'}
# The scores the tiles are chosen from at test time, the sampling, and whether the sampling
# has a temperature, for each strategy of the evaluation.
STRATEGIES = {
    'selector_sample': ('score map s of the U-Net', 'weighted sampling', True),
    'selector_topk': ('score map s of the U-Net', 'top k', False),
    'attention_sample': ('attention a of the MIL head, every tile encoded', 'weighted sampling', True),
    'attention_topk': ('attention a of the MIL head, every tile encoded', 'top k', False),
    'hema_sample': ('haematoxylin density of the thumbnail', 'weighted sampling', True),
    'hema_topk': ('haematoxylin density of the thumbnail', 'top k', False),
    'random': ('none', 'uniform sampling', False),
    'grid': ('none', 'regular grid', False),
    'thumbnail': ('none', 'no tiles', False),
    'zoommil': ('attention of ZoomMIL at 5x, then at 10x', 'top k at 5x and at 10x', False),
    'hdmil_threshold': ('score of LIPN on the 1.25x view of each tile', 'tiles over its threshold', False),
    'hdmil_topk': ('score of LIPN on the 1.25x view of each tile', 'top k', False),
    'lrmil_5x': ('none', 'every tile at 5x', False),
    'lrmil_10x': ('none', 'every tile at 10x', False),
}
# Magnification of the tiles each LRMIL student reads.
LRMIL_MAGNIFICATION = {'lrmil_5x': '5x', 'lrmil_10x': '10x'}
# The strategy whose number of tiles is set by the method itself (one mean per slide set), and
# the key its AUROC is kept under.
RULE_STRATEGY, RULE_K = 'hdmil_threshold', -1
IXTLI_DEFAULTS = {'head': 'abmil', 'clustering': 0.0, 'dropout': 0.0, 'selector': 'unet'}
UNETS = {'resnet34': 'U-Net', 'simple': 'U-Net (small, random weights)'}
BRANCHES = {'sandwich': 'three branches', 'drawn': 'one branch, drawn k', 'fixed': 'one branch, k'}
TOP = {'all': 'whole bag', 'max': 'k_max tiles'}
# How each head combines the tiles read into the slide vector.
AGGREGATION = {'ABMIL gated': 'gated attention, weighted average',
               'CLAM-SB': 'gated attention, weighted average',
               'CLAM-MB': 'gated attention per class, weighted average per class',
               'DSMIL': 'attention to the critical tile, weighted average',
               'ACMIL': 'gated attention in 5 branches, weighted average',
               'TransMIL': 'transformer with class token',
               'DTFD-MIL': 'gated attention in 4 pseudo-bags, two tiers',
               'ZoomMIL': 'gated attention at each magnification, sum of the three',
               'HDMIL': 'gated attention per class on the kept tiles, KAN classifiers',
               'LRMIL': 'attention, weighted average',
               THUMBNAIL_CNN: 'none'}
SCORE_POOLING = 'weighted average by the score map s, no attention'
# The columns, by module: tile selection, MIL head, training, then the results.
COLUMNS = ['cohort', 'encoder',
           'thumbnail_px', 'scores_predicted_by', 'score_grid', 'selection_scores', 'sampling', 'sample_T',
           'tile_magnification', 'tiles_kept',
           'mil_head', 'aggregation',
           'training', 'branches', 'k', 'k_min', 'k_max', 'top_branch', 'validation_tiles', 'relaxed_topk',
           'tau_start', 'tau_end', 'alignment_lambda', 'instance_loss_ratio',
           'dropout', 'optimizer', 'lr', 'weight_decay', 'epochs_max', 'patience']
BUDGETS = [0, 4096, 2048, 1024, 512, 256, 128, 64, 32, 16, 8, 4]


def read_yaml(path):
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def relaxed_topk(relaxation, solver):
    if relaxation == 'st':
        return 'straight-through'
    return {'closed': 'closed-form soft top-k', 'sinkhorn': 'Sinkhorn soft top-k'}[solver]


def budget_settings(r):
    """Training budgets of an ixtli run; the columns a branch scheme does not use stay empty.

    Three branches read ``k_min`` tiles, a budget drawn on ``[k_min, k_max]`` and the top branch;
    one branch with a drawn k reads the budget drawn on ``[k_min, k_max]``; one branch with k
    reads ``k`` tiles.
    """
    out = {'branches': BRANCHES[r['budgets']], 'k': '', 'k_min': '', 'k_max': '', 'top_branch': ''}
    if r['budgets'] == 'fixed':
        out['k'] = r['k']
    else:
        out.update(k_min=r['k_min'], k_max=r['k_max'] or r['k'])
        if r['budgets'] == 'sandwich':
            out['top_branch'] = TOP[r['top']]
    return out


def run_settings(run_dir):
    """The components and settings of a run, as table columns, plus its kind of model."""
    r = read_yaml(os.path.join(run_dir, 'run.yaml'))
    model = r.get('model')
    out = dict.fromkeys(COLUMNS, '')
    out['lr'], out['weight_decay'] = r.get('lr', ''), r.get('weight_decay', '')
    out['epochs_max'], out['patience'] = r.get('epochs', ''), r.get('patience', '')
    if model == 'ixtli':
        r = {**IXTLI_DEFAULTS, **r}
        clustering = float(r['clustering'] or 0)
        head = 'CLAM-SB' if r['head'] == 'abmil' and clustering > 0 else HEADS[r['head']]
        no_unet = r['selector'] == 'none'
        out.update(scores_predicted_by='' if no_unet else UNETS[r['unet_arch']],
                   thumbnail_px='' if no_unet else r['thumbnail_size'],
                   score_grid='' if no_unet else r['grid_size'],
                   mil_head=head,
                   aggregation=AGGREGATION[head] if r['pool'] == 'attention' else SCORE_POOLING,
                   training='random tiles, no U-Net' if no_unet else 'together with the U-Net',
                   validation_tiles=r['k'], **budget_settings(r),
                   relaxed_topk=relaxed_topk(r['relaxation'], r['topk']),
                   tau_start=r['tau'], tau_end=r['tau_final'], alignment_lambda=r['attn_align'],
                   instance_loss_ratio=clustering, dropout=r['dropout'], optimizer='Adam')
        return out, 'ixtli', r['sample_temperature']
    if model in ('clam_sb', 'clam_mb'):
        bag = float(r.get('bag_weight', 0.7))
        name = 'ABMIL gated' if model == 'clam_sb' and bag == 1.0 else MODELS[model]
        # CLAM mixes bag_weight * bag loss + (1 - bag_weight) * instance loss: the ratio of the
        # two weights is the instance loss weight of ixtli (0.43 for CLAM's 0.7).
        out.update(mil_head=name, aggregation=AGGREGATION[name], training='every tile',
                   validation_tiles='every tile', instance_loss_ratio=round((1 - bag) / bag, 2),
                   dropout=r.get('dropout', 0.25), optimizer='Adam')
        return out, 'full bag', None
    if model in ('dsmil', 'acmil', 'transmil', 'dtfd_mil'):
        out.update(mil_head=MODELS[model], aggregation=AGGREGATION[MODELS[model]], training='every tile',
                   validation_tiles='every tile', optimizer=OPTIMIZERS.get(r.get('optimizer', ''), r.get('optimizer', '')))
        return out, 'full bag', None
    if model == 'zoommil':
        out.update(mil_head='ZoomMIL', aggregation=AGGREGATION['ZoomMIL'], training='together with its selection',
                   relaxed_topk='perturbed top-k', validation_tiles=4 * r['k'], dropout=r.get('dropout', 0.25),
                   optimizer='Adam', tile_magnification=' → '.join(r.get('levels', ['5x', '10x', '20x'])),
                   _k=r['k'])
        return out, 'zoommil', None
    if model == 'hdmil':
        # DMIN, then LIPN: the learning rates, weight decays, epochs and patiences of both.
        out.update(mil_head='HDMIL', aggregation=AGGREGATION['HDMIL'],
                   scores_predicted_by='LIPN (MobileNetV4)',
                   training='every tile, then its 1.25x selector distilled',
                   validation_tiles='every tile', instance_loss_ratio=0.43, dropout=r.get('dropout', 0.25),
                   optimizer='Adam', tile_magnification='1.25x → 20x',
                   lr=f"{r['dmin_lr']}, {r['lipn_lr']}", weight_decay=f"{r['dmin_weight_decay']}, {r['lipn_weight_decay']}",
                   epochs_max=f"{r['dmin_epochs']}, {r['lipn_epochs']}", patience=f"{r['dmin_patience']}, {r['lipn_patience']}")
        return out, 'hdmil', None
    if model == 'lrmil':
        out.update(mil_head='LRMIL', aggregation=AGGREGATION['LRMIL'],
                   training='every tile at 5x or 10x, distilled from a 20x teacher',
                   validation_tiles='every tile', instance_loss_ratio=round(r['lambda_hard'] / r['lambda_ce'], 2),
                   dropout=0.0, optimizer='Adam', epochs_max=r.get('max_epochs', ''))
        return out, 'lrmil', None
    if model == 'thumbnail':
        out.update(mil_head=THUMBNAIL_CNN, aggregation=AGGREGATION[THUMBNAIL_CNN], training='thumbnail only',
                   thumbnail_px=r.get('thumbnail_size', ''), optimizer='Adam')
        return out, 'thumbnail', None
    return None, None, None


def results(ev_dir):
    """Test AUROC per strategy and budget, mean over draws then folds, and the mean number of
    tiles of the rule strategy; None if folds are missing."""
    files = sorted(glob.glob(os.path.join(ev_dir, 'fold_*_metrics.csv')))
    if len(files) < 10:
        return None, None
    df = pd.concat(pd.read_csv(f) for f in files)
    rule = df['strategy'] == RULE_STRATEGY
    kept = df.loc[rule, 'k'].mean() if rule.any() else None
    df.loc[rule, 'k'] = RULE_K
    return df.groupby(['strategy', 'k'])['auroc'].mean(), kept


def experiment_numbers(keys, path):
    """Number of each experiment: the one recorded in ``path``, or the next free one, recorded."""
    known = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=['experiment', 'key'])
    ids = dict(zip(known['key'], known['experiment'].astype(int)))
    new = [k for k in keys if k not in ids]
    if new:
        start = max(ids.values(), default=0) + 1
        ids.update({k: start + i for i, k in enumerate(new)})
        pd.DataFrame({'experiment': list(ids.values()), 'key': list(ids)}).to_csv(path, index=False)
    return [ids[k] for k in keys]


def canonical_of(path):
    """Run and strategy of the combination named ixtli, from the registry's ``canonical`` key."""
    if not path:
        return None, None
    c = read_yaml(path).get('canonical') or {}
    return c.get('run'), c.get('strategy')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', required=True, help='output root of the runs')
    p.add_argument('--registry', default=None, help='site registry, for the canonical combination')
    p.add_argument('--out', required=True, help='CSV file to write')
    p.add_argument('--html', default=None, help='viewer page to write next to the CSV')
    p.add_argument('--ids', default=None,
                   help='numbers of the experiments, kept across builds; default <root>/experiment_ids.csv')
    args = p.parse_args(argv)
    canon_run, canon_strategy = canonical_of(args.registry)

    rows = []
    for run_dir in sorted(glob.glob(os.path.join(args.root, '*', '*', ''))):
        run_dir = run_dir.rstrip('/')
        cohort_dir, run = os.path.basename(os.path.dirname(run_dir)), os.path.basename(run_dir)
        base, encoder, magnification = cohort_dir, 'CONCH v1.5', '20x'
        for suffix, name in ENCODERS.items():
            if base.endswith('_' + suffix):
                base, encoder = base[:-len(suffix) - 1], name
        for suffix, name in MAGNIFICATIONS.items():
            if base.endswith('_' + suffix):
                base, magnification = base[:-len(suffix) - 1], name
        if base not in COHORTS or not os.path.exists(os.path.join(run_dir, 'run.yaml')):
            continue
        settings, kind, run_T = run_settings(run_dir)
        if settings is None:
            continue
        for ev_dir in sorted(glob.glob(os.path.join(run_dir, 'evaluation*'))):
            name = os.path.basename(ev_dir)
            if not os.path.isdir(ev_dir):
                continue
            selector_run = name.split('evaluation_selector-', 1)[1] if name.startswith('evaluation_selector-') else ''
            selector_dir = os.path.join(args.root, cohort_dir, selector_run) if selector_run else ''
            trained_on = ''
            if selector_run:
                # A selector of another cohort is named by the checkpoints of the evaluation.
                ev = os.path.join(ev_dir, 'evaluation.yaml')
                weights = str(read_yaml(ev).get('selector') or '') if os.path.exists(ev) else ''
                other = os.path.dirname(os.path.dirname(weights))
                if weights and os.path.basename(os.path.dirname(other)) != cohort_dir:
                    selector_dir = other
                    trained_on = COHORTS.get(os.path.basename(os.path.dirname(other)), '')
            if name != 'evaluation' and not selector_run:
                continue
            res, kept = results(ev_dir)
            if res is None:
                continue
            sel = read_yaml(os.path.join(selector_dir, 'run.yaml')) if selector_run else {}
            for strategy in sorted({s for s, _ in res.index if s in STRATEGIES}, key=list(STRATEGIES).index):
                if selector_run and not strategy.startswith('selector_'):
                    continue
                row = dict(settings, cohort=COHORTS[base], encoder=encoder,
                           _canon=run == canon_run and strategy == canon_strategy and not selector_run,
                           _key=f'{cohort_dir}/{run}/{name}/{strategy}')
                row['selection_scores'], row['sampling'], has_T = STRATEGIES[strategy]
                if not row['tile_magnification'] and kind != 'thumbnail':
                    row['tile_magnification'] = magnification
                if kind == 'lrmil':
                    row['tile_magnification'] = LRMIL_MAGNIFICATION[strategy]
                if kind == 'zoommil':
                    row['sampling'] = f"top {row['_k']} at 5x and at 10x"
                if strategy == RULE_STRATEGY:
                    row['tiles_kept'] = round(kept)
                    row['auroc_rule'] = round(float(res[(strategy, RULE_K)]), 4)
                selector_T = sel.get('sample_temperature', 1.0) if selector_run else run_T
                row['sample_T'] = ('' if not has_T else
                                   selector_T if strategy == 'selector_sample' else 1.0)
                if selector_run:
                    row.update(scores_predicted_by=UNETS[sel.get('unet_arch', 'resnet34')]
                               + (f', trained on {trained_on}' if trained_on else ''),
                               thumbnail_px=sel.get('thumbnail_size', 1024),
                               score_grid=sel.get('grid_size', 336))
                if strategy.startswith('hema_') and row['thumbnail_px'] == '':
                    row['thumbnail_px'] = 1024                      # the evaluation's default
                for b in BUDGETS:
                    v = res.get((strategy, b))
                    row['auroc_all' if b == 0 else f'auroc_{b}'] = '' if v is None else round(float(v), 4)
                rows.append(row)
    cols = COLUMNS + ['auroc_all', 'auroc_rule'] + [f'auroc_{b}' for b in BUDGETS[1:]]
    table = pd.DataFrame(rows, columns=cols + ['_canon', '_key'])
    order = {'cohort': list(COHORTS.values()), 'encoder': ENCODER_ORDER, 'mil_head': HEAD_ORDER}
    table['_k64'] = pd.to_numeric(table['auroc_64'], errors='coerce').fillna(
        pd.to_numeric(table['auroc_all'], errors='coerce'))
    table = table.sort_values(
        ['cohort', 'encoder', 'mil_head', '_k64'],
        key=lambda c: c.map({v: i for i, v in enumerate(order[c.name])}) if c.name in order else -c,
    ).drop(columns='_k64').reset_index(drop=True)
    table.insert(0, 'experiment', experiment_numbers(table['_key'], args.ids or os.path.join(args.root, 'experiment_ids.csv')))
    canonical = [int(i) for i in table.index[table['_canon']]]
    table = table.drop(columns=['_canon', '_key'])
    table.to_csv(args.out, index=False)
    print(f'{len(table)} experiments -> {args.out}')
    if args.html:
        template = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'ixtli',
                                'plots', 'results.html')
        with open(template) as fh:
            page = fh.read()
        data = json.loads(table.to_json(orient='split'))
        page = (page.replace('__COLUMNS__', json.dumps(data['columns']))
                    .replace('__ROWS__', json.dumps(data['data']))
                    .replace('__COHORTS__', json.dumps(list(COHORTS.values())))
                    .replace('__ENCODERS__', json.dumps(ENCODER_ORDER))
                    .replace('__HEADS__', json.dumps(HEAD_ORDER))
                    .replace('__CANONICAL__', json.dumps(canonical))
                    .replace('__CSV__', os.path.basename(args.out))
                    .replace('__BUILT__', pd.Timestamp.now().strftime('%d %b %Y %H:%M')))
        with open(args.html, 'w') as fh:
            fh.write(page)
        print(f'viewer -> {args.html}')


if __name__ == '__main__':
    main()
