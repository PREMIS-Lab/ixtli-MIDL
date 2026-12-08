"""Uncertainty, significance and calibration of the main results, from the saved predictions.

For one cohort, every row of the main table (the seven full-bag models with every tile, ABMIL
on every 5x tile, the thumbnail classifier, random tiles and the attention oracle with ABMIL,
ixtli, ZoomMIL, HDMIL, ADMIL with its teacher, EAGLE and attention sampling) is read from the
predictions its evaluation saved, the ten folds pooled: every slide is in the test partition of
one fold. For each row and budget:

- the AUROC of each fold, its mean and its standard deviation over the ten folds (the fold
  variance);
- the AUROC of the pooled test slides with its 95% bootstrap interval (the finite test set):
  1,000 resamples of the patients, each taking every slide of the patients it draws, so that
  the slides of one patient stay together (``--groups``; without it, every slide is its own
  group); for a strategy with draws, the AUROC of each draw averaged over the draws, in the
  estimate and in every resample;
- the expected calibration error (15 equal-width bins of the top-class probability) and the
  Brier score (squared error of the class-1 probability for two classes, summed over the
  classes otherwise), averaged over the draws;
- for two classes, the sensitivity and specificity of class 1 at the decision of the model
  (the class of highest probability), the positive likelihood ratio LR+ = sensitivity /
  (1 - specificity) and the specificity at 95% sensitivity on the pooled ROC curve, each
  averaged over the draws;
- the balanced accuracy and the Matthews correlation coefficient of the predicted class (the
  multi-class form for more than two classes), averaged over the draws;
- a 95% interval for each of these, from the same resamples of the patients as the AUROC;
- for every class, the one-vs-rest AUROC with its interval, and the confusion matrix of the
  predicted class, its counts averaged over the draws.

Each claim of ixtli is then tested against its reference: a Wilcoxon signed-rank test over the
ten paired fold AUROCs, and a paired bootstrap of the difference of the pooled AUROCs (the same
resamples of the patients for both), with its 95% interval and two-sided p-value. The p-values
of each test are also adjusted over the claims of the cohort (Holm).

``--claims-set 256`` adds the operating points of 128 and 256 tiles: the rows of ixtli and of
random tiles at 128 and 256 tiles and of attention sampling at 256, and three claims to the
family, ixtli at 256 tiles against the full bag (ABMIL, every tile) and against random tiles at
256, and ixtli at 128 tiles against the full bag. ``--versus-full-bag`` tests every method of
``VERSUS_FULL_BAG`` against the full bag with the same paired tests, adjusted over these
comparisons of the cohort (Holm).

``--deploy`` is the deployment budget, 64 tiles by default: every row, claim and comparison with
the full bag at 64 tiles is read at this budget instead (ixtli, random tiles, the attention
oracle, HDMIL top k, ADMIL, EAGLE and attention sampling), ZoomMIL k = 16 from the evaluation
of its run at this budget (``evaluation_<deploy>``, its model zooming into more tiles per level at
test); the rows and claims at 16 and 4 tiles stay, so that the family keeps its claims.

Writes ``<out>_rows.csv``, ``<out>_tests.csv``, ``<out>_perclass.csv`` and ``<out>_confusion.csv``,
and ``<out>_vs_full_bag.csv`` with ``--versus-full-bag``.

Usage::

    python scripts/result_statistics.py --cohort tcga_brca_er --groups cohorts/tcga_brca_er/labels.csv \
        --out "$IXTLI_OUTPUT/stats/tcga_brca_er"
    python scripts/result_statistics.py --cohort tcga_brca_er --groups cohorts/tcga_brca_er/labels.csv \
        --claims-set 256 --versus-full-bag --out "$IXTLI_OUTPUT/stats_256/tcga_brca_er"
    python scripts/result_statistics.py --cohort tcga_brca_er --groups cohorts/tcga_brca_er/labels.csv \
        --deploy 256 --out "$IXTLI_OUTPUT/stats_k256/tcga_brca_er"
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from ixtli import config

BUDGETS = (0, 64, 16, 4)
# Rows: name, run directory (under the output root), strategy, budgets read, and the evaluation
# directory of the run when it is not ``evaluation``.
ROWS = [
    ('ABMIL, every tile', '{c}/abmil_nodropout', 'random', (0,)),
    ('CLAM-SB, every tile', '{c}/clam', 'random', (0,)),
    ('CLAM-MB, every tile', '{c}/clam_mb', 'random', (0,)),
    ('DSMIL, every tile', '{c}/dsmil', 'random', (0,)),
    ('ACMIL, every tile', '{c}/acmil', 'random', (0,)),
    ('TransMIL, every tile', '{c}/transmil', 'random', (0,)),
    ('DTFD-MIL, every tile', '{c}/dtfd_mil', 'random', (0,)),
    ('ABMIL on every 5x tile', '{c}_5x/abmil_nodropout', 'random', (0,)),
    ('thumbnail CNN', '{c}/thumbnail', 'thumbnail', (0,)),
    ('random tiles, ABMIL', '{c}/abmil_nodropout', 'random', (64, 16, 4)),
    ('attention oracle, ABMIL', '{c}/abmil_nodropout', 'attention_topk', (64, 16, 4)),
    ('ixtli', '{c}/ixtli_temp05_seed32', 'selector_sample', (0, 64, 16, 4)),
    ('ZoomMIL k = 16', '{c}/zoommil_k16', 'zoommil', (64,)),
    ('ZoomMIL k = 4', '{c}/zoommil_k4', 'zoommil', (16,)),
    ('HDMIL, its threshold', '{c}/hdmil', 'hdmil_threshold', (None,)),
    ('HDMIL, top k (our modification)', '{c}/hdmil', 'hdmil_topk', (64,)),
    ('ADMIL teacher, every tile', '{c}/admil', 'admil_teacher', (0,)),
    ('ADMIL', '{c}/admil', 'admil', (64, 16, 4)),
    ('EAGLE', '{c}/eagle', 'eagle', (64, 16, 4)),
    # attention sampling: the model trained at 64 tiles, ixtli's validation budget, at every budget
    ('attention sampling', '{c}/ats', 'ats', (64, 4), 'evaluation_trained_k64'),
]
# Claims: ixtli at a budget against a reference row at its budget.
CLAIMS = [
    (64, 'ABMIL, every tile', 0), (64, 'CLAM-SB, every tile', 0), (64, 'random tiles, ABMIL', 64),
    (64, 'attention oracle, ABMIL', 64), (64, 'ZoomMIL k = 16', 64), (64, 'HDMIL, its threshold', None),
    (64, 'HDMIL, top k (our modification)', 64), (64, 'ADMIL', 64), (64, 'EAGLE', 64),
    (64, 'attention sampling', 64), (16, 'ZoomMIL k = 4', 16),
    (4, 'random tiles, ABMIL', 4), (4, 'attention oracle, ABMIL', 4), (4, 'ADMIL', 4), (4, 'EAGLE', 4),
    (4, 'attention sampling', 4),
]
# ``--claims-set 256``: the budgets added to rows, and the claims added to the family.
BUDGETS_256 = {'ixtli': (256, 128), 'random tiles, ABMIL': (256, 128), 'attention sampling': (256,)}
CLAIMS_256 = [(256, 'ABMIL, every tile', 0), (256, 'random tiles, ABMIL', 256), (128, 'ABMIL, every tile', 0)]
# ``--versus-full-bag``: rows and budgets tested against the full bag, ABMIL on every tile.
FULL_BAG = ('ABMIL, every tile', 0)
VERSUS_FULL_BAG = [('ZoomMIL k = 16', 64), ('HDMIL, its threshold', None), ('ADMIL', 64), ('EAGLE', 64),
                   ('attention sampling', 64),
                   ('random tiles, ABMIL', 64), ('ixtli', 4), ('ixtli', 64), ('ixtli', 128), ('ixtli', 256)]
TEST_COLUMNS = ('slides', 'auroc_diff_pooled', 'diff_ci_low', 'diff_ci_high', 'p_bootstrap', 'folds_better',
                'auroc_diff_fold_mean', 'p_wilcoxon')
# ``--deploy``: the budget of ``ROWS``, ``CLAIMS`` and ``VERSUS_FULL_BAG`` that it replaces, and the
# evaluation directory of the rows that reach another budget in an evaluation of their own.
DEPLOY = 64
DEPLOY_EVALUATION = {'ZoomMIL k = 16': 'evaluation_{deploy}'}


def at_deploy(rows, claims, versus, deploy):
    """The rows, claims and comparisons with the full bag with the budget ``DEPLOY`` replaced by
    ``deploy``, each row of ``DEPLOY_EVALUATION`` read from its evaluation at ``deploy``; unchanged
    when ``deploy`` is ``DEPLOY``."""
    if deploy == DEPLOY:
        return rows, claims, versus

    def move(b):
        return deploy if b == DEPLOY else b

    rows = [(name, run, strategy, tuple(move(b) for b in budgets),
             *([DEPLOY_EVALUATION[name].format(deploy=deploy)] if name in DEPLOY_EVALUATION else rest))
            for name, run, strategy, budgets, *rest in rows]
    claims = [(move(k), ref, move(kb)) for k, ref, kb in claims]
    versus = list(dict.fromkeys((name, move(b)) for name, b in versus))
    return rows, claims, versus


def load(root, run, strategy, budget, evaluation='evaluation'):
    """Pooled predictions of a run's strategy at a budget: slide ids, labels, probabilities
    [slides, draws, classes], and the AUROC of each fold from its metrics; None if a fold is
    missing. ``budget`` None reads the strategy's only budget (HDMIL's threshold)."""
    ev = os.path.join(root, run, evaluation)
    ids, ys, ps, folds = [], [], [], []
    for k in range(10):
        f = os.path.join(ev, 'predictions', f'fold_{k}_{strategy}.npz')
        m = os.path.join(ev, f'fold_{k}_metrics.csv')
        if not (os.path.exists(f) and os.path.exists(m)):
            return None
        z = np.load(f)
        budgets = list(z['budgets'])
        b = 0 if budget is None else budgets.index(budget) if budget in budgets else None
        if b is None:
            return None
        ids.append(z['slide_ids'])
        ys.append(z['labels'])
        ps.append(z['probs'][b])
        met = pd.read_csv(m)
        met = met[met.strategy == strategy]
        folds.append(float(met.auroc.iloc[0] if budget is None else met[met.k == budget].auroc.iloc[0]))
    order = np.argsort(np.concatenate(ids), kind='stable')
    return (np.concatenate(ids)[order], np.concatenate(ys)[order], np.concatenate(ps)[order].astype(np.float64),
            np.array(folds))


def auroc_draws(y, p):
    """AUROC of each draw, [draws]: class 1 for two classes, macro one-vs-rest otherwise,
    from the ranks (Mann-Whitney), ties averaged."""
    classes = [1] if p.shape[2] == 2 else np.unique(y)
    out = []
    for c in classes:
        pos = y == c
        n1, n0 = pos.sum(), (~pos).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(p[:, :, c], axis=0)
        out.append((r[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0))
    return np.mean(out, axis=0)


def read_groups(path):
    """Group of every slide of a label table, keyed by slide id: the ``patient`` column, else
    ``case_id``, else the slide itself."""
    df = pd.read_csv(path, dtype=str)
    column = next((c for c in ('patient', 'case_id') if c in df.columns), 'slide_id')
    return dict(zip(df.slide_id.str.strip(), df[column].str.strip())), column


def cluster_resamples(ids, groups, n, seed):
    """``n`` bootstrap resamples of the slides ``ids`` by group: each draws as many groups as
    there are, with replacement, and takes every slide of each group drawn. A slide outside
    ``groups`` is its own group. Returns a list of index arrays into ``ids``."""
    labels = np.array([groups.get(i, i) for i in ids])
    members = {g: np.flatnonzero(labels == g) for g in np.unique(labels)}
    keys = list(members)
    rng = np.random.default_rng(seed)
    return [np.concatenate([members[keys[j]] for j in rng.integers(0, len(keys), len(keys))])
            for _ in range(n)]


def pooled_metrics(y, p, bins=15):
    """The metrics of the pooled predictions other than the AUROC, each the mean over the draws:
    ECE (top class, ``bins`` equal-width bins), Brier score (squared error of the class-1
    probability for two classes, summed over the classes otherwise), balanced accuracy and MCC of
    the predicted class, and for two classes the sensitivity and specificity of class 1 at the
    decision, LR+ and the specificity at 95% sensitivity (NaN otherwise). ``p`` is
    [slides, draws, classes]."""
    n, d, k = p.shape
    pred, conf = p.argmax(2), p.max(2)
    correct = pred == y[:, None]
    # ECE: per draw and bin, the gap between accuracy and confidence weighted by the bin's share
    b = np.minimum((conf * bins).astype(int), bins - 1) + bins * np.arange(d)[None, :]
    acc = np.bincount(b.ravel(), weights=correct.ravel().astype(float), minlength=d * bins).reshape(d, bins)
    cf = np.bincount(b.ravel(), weights=conf.ravel(), minlength=d * bins).reshape(d, bins)
    ece = (np.abs(acc - cf) / n).sum(1)
    if k == 2:
        brier = ((p[:, :, 1] - y[:, None]) ** 2).mean(0)
    else:
        brier = ((p - np.eye(k)[y][:, None, :]) ** 2).sum(2).mean(0)
    # confusion matrix of every draw, [draws, true, predicted]
    cm = np.bincount((np.arange(d)[None, :] * k * k + y[:, None] * k + pred).ravel(),
                     minlength=d * k * k).reshape(d, k, k).astype(float)
    present = cm.sum(2) > 0
    recall = np.where(present, np.diagonal(cm, axis1=1, axis2=2) / np.maximum(cm.sum(2), 1), np.nan)
    balanced = np.nanmean(recall, axis=1)
    t, q = cm.sum(2), cm.sum(1)
    c, s = np.trace(cm, axis1=1, axis2=2), cm.sum((1, 2))
    den = np.sqrt((s ** 2 - (q ** 2).sum(1)) * (s ** 2 - (t ** 2).sum(1)))
    mcc = np.where(den > 0, (c * s - (t * q).sum(1)) / np.where(den > 0, den, 1), 0.0)
    out = {'ece': ece.mean(), 'brier': brier.mean(), 'balanced_accuracy': balanced.mean(), 'mcc': mcc.mean()}
    if k == 2:
        pos = y == 1
        sens = cm[:, 1, 1] / cm[:, 1].sum(1)
        spec = cm[:, 0, 0] / cm[:, 0].sum(1)
        with np.errstate(divide='ignore'):
            lr = np.where(spec < 1, sens / (1 - spec), np.nan)
        threshold = np.percentile(p[pos, :, 1], 5, axis=0)          # the largest threshold with 95% sensitivity
        spec95 = (p[~pos, :, 1] < threshold[None, :]).mean(0)
        out.update(sensitivity=sens.mean(), specificity=spec.mean(), lr_plus=np.nanmean(lr),
                   specificity_at_95_sensitivity=spec95.mean())
    else:
        out.update(sensitivity=np.nan, specificity=np.nan, lr_plus=np.nan, specificity_at_95_sensitivity=np.nan)
    out['confusion'] = cm.mean(0)
    return out


POOLED = ('ece', 'brier', 'sensitivity', 'specificity', 'lr_plus', 'specificity_at_95_sensitivity',
          'balanced_accuracy', 'mcc')


def auroc_per_class(y, p):
    """One-vs-rest AUROC of every class present, averaged over the draws: {class: AUROC}."""
    out = {}
    for c in range(p.shape[2]):
        pos = y == c
        n1, n0 = pos.sum(), (~pos).sum()
        if n1 == 0 or n0 == 0:
            continue
        r = rankdata(p[:, :, c], axis=0)
        out[c] = float(((r[pos].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0)).mean())
    return out


def paired_test(a, r, resamples_of, n_resamples):
    """Paired comparison of the predictions ``a`` with the reference ``r`` (tuples of
    :func:`load`) on their common slides.

    Returns the pooled AUROC of each, their difference with its 95% interval and two-sided
    p-value from the paired bootstrap (the same resamples of the patients for both, from
    ``resamples_of``), the folds where ``a`` has the higher AUROC, the mean of the per-fold
    differences and the p-value of the Wilcoxon signed-rank test over the paired fold AUROCs.
    """
    common = np.intersect1d(a[0], r[0])
    ia, ir = np.searchsorted(a[0], common), np.searchsorted(r[0], common)
    y, pa, pr = a[1][ia], a[2][ia], r[2][ir]
    auc_a, auc_r = auroc_draws(y, pa).mean(), auroc_draws(y, pr).mean()
    bd = np.array([auroc_draws(y[i], pa[i]).mean() - auroc_draws(y[i], pr[i]).mean()
                   for i in resamples_of(common)])
    p_boot = max(min(1.0, 2 * min((bd <= 0).mean(), (bd >= 0).mean())), 1 / n_resamples)
    fd = a[3] - r[3]
    p_wil = wilcoxon(a[3], r[3]).pvalue if np.any(fd != 0) else 1.0
    return {'slides': len(y), 'auroc_pooled': auc_a, 'auroc_pooled_reference': auc_r, 'auroc_diff_pooled': auc_a - auc_r,
            'diff_ci_low': np.percentile(bd, 2.5), 'diff_ci_high': np.percentile(bd, 97.5), 'p_bootstrap': p_boot,
            'folds_better': int((fd > 0).sum()), 'auroc_diff_fold_mean': fd.mean(), 'p_wilcoxon': p_wil}


def holm(p):
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    idx = np.argsort(p[ok])
    q = np.minimum(1, np.maximum.accumulate(p[ok][idx] * (ok.sum() - np.arange(ok.sum()))))
    vals = np.empty(ok.sum())
    vals[idx] = q
    out[ok] = vals
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True, help='cohort name, the directory under the output root')
    p.add_argument('--out', required=True, help='output path without extension')
    p.add_argument('--groups', default=None,
                   help='label table with the patient (or case_id) of every slide; the unit of the bootstrap')
    p.add_argument('--resamples', type=int, default=1000)
    p.add_argument('--seed', type=int, default=32)
    p.add_argument('--output-root', default=None, help=f'defaults to ${config.OUTPUT_ENV}')
    p.add_argument('--claims-set', choices=('main', '256'), default='main',
                   help='main: the rows and claims of the main results; 256: also 128 and 256 tiles')
    p.add_argument('--versus-full-bag', action='store_true',
                   help='also test every method of VERSUS_FULL_BAG against the full bag')
    p.add_argument('--deploy', type=int, default=DEPLOY,
                   help='deployment budget: the rows, claims and comparisons at 64 tiles read at this budget')
    args = p.parse_args(argv)
    if args.deploy != DEPLOY and args.claims_set == '256':
        p.error('--deploy and --claims-set 256 both set the budgets beyond 64 tiles; give one of them')
    if args.claims_set == '256':
        rows_spec = [(name, run, strategy, budgets + BUDGETS_256.get(name, ()), *rest)
                     for name, run, strategy, budgets, *rest in ROWS]
        claims = CLAIMS + CLAIMS_256
    else:
        rows_spec, claims = ROWS, CLAIMS
    rows_spec, claims, versus_full_bag = at_deploy(rows_spec, claims, VERSUS_FULL_BAG, args.deploy)
    root = config.output_root(args.output_root)
    groups, column = read_groups(args.groups) if args.groups else ({}, 'slide_id')
    print(f'bootstrap unit: {column}' + (f' of {args.groups}' if args.groups else ''), flush=True)
    data, rows, perclass, confusion = {}, [], [], []
    resamples = {}                     # by the slides of a row, so that rows on the same slides share them

    def resamples_of(ids):
        key = tuple(ids)
        if key not in resamples:
            resamples[key] = cluster_resamples(ids, groups, args.resamples, args.seed)
        return resamples[key]

    for name, run, strategy, budgets, *evaluation in rows_spec:
        for b in budgets:
            d = load(root, run.format(c=args.cohort), strategy, b, *evaluation)
            if d is None:
                continue
            ids, y, prob, folds = d
            data[(name, b)] = d
            point = auroc_draws(y, prob).mean()
            samples = resamples_of(ids)
            res = np.array([auroc_draws(y[i], prob[i]).mean() for i in samples])
            m = pooled_metrics(y, prob)
            boot = [pooled_metrics(y[i], prob[i]) for i in samples]
            tiles = 'all' if b == 0 else 'own' if b is None else b
            row = {'cohort': args.cohort, 'method': name, 'tiles': tiles,
                   'slides': len(y), 'groups': len({groups.get(i, i) for i in ids}), 'draws': prob.shape[1],
                   'auroc_fold_mean': folds.mean(), 'auroc_fold_std': folds.std(ddof=1), 'auroc_pooled': point,
                   'ci_low': np.percentile(res, 2.5), 'ci_high': np.percentile(res, 97.5)}
            for key in POOLED:
                vals = np.array([r[key] for r in boot], dtype=float)
                row[key] = m[key]
                row[f'{key}_ci_low'] = np.nanpercentile(vals, 2.5) if np.isfinite(vals).any() else np.nan
                row[f'{key}_ci_high'] = np.nanpercentile(vals, 97.5) if np.isfinite(vals).any() else np.nan
            rows.append(row)
            per_class = auroc_per_class(y, prob)
            boot_class = [auroc_per_class(y[i], prob[i]) for i in samples]
            for c, v in per_class.items():
                vals = np.array([r.get(c, np.nan) for r in boot_class])
                perclass.append({'cohort': args.cohort, 'method': name, 'tiles': tiles, 'class': c, 'slides': int((y == c).sum()),
                                 'auroc': v, 'ci_low': np.nanpercentile(vals, 2.5), 'ci_high': np.nanpercentile(vals, 97.5)})
            for t_, pred_ in np.ndindex(m['confusion'].shape):
                confusion.append({'cohort': args.cohort, 'method': name, 'tiles': tiles, 'true': t_, 'predicted': pred_,
                                  'count': m['confusion'][t_, pred_]})
            print(f"{name:40s} {tiles!s:>4s}  folds {folds.mean():.3f} ± {folds.std(ddof=1):.3f}  "
                  f"pooled {point:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]  ECE {m['ece']:.3f}  Brier {m['brier']:.3f}  "
                  f"BA {m['balanced_accuracy']:.3f}  MCC {m['mcc']:.3f}", flush=True)
    tests = []
    for k, ref, kb in claims:
        a, r = data.get(('ixtli', k)), data.get((ref, kb))
        if a is None or r is None:
            continue
        res = paired_test(a, r, resamples_of, args.resamples)
        tests.append({'cohort': args.cohort, 'claim': f'ixtli at {k} tiles vs {ref}'
                      + ('' if kb in (0, None) else f' at {kb} tiles'),
                      **{'folds_ixtli_better' if c == 'folds_better' else c: res[c] for c in TEST_COLUMNS}})
    t = pd.DataFrame(tests)
    if len(t):
        t['p_bootstrap_holm'] = holm(t.p_bootstrap)
        t['p_wilcoxon_holm'] = holm(t.p_wilcoxon)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(rows).round(4).to_csv(args.out + '_rows.csv', index=False)
    t.round(4).to_csv(args.out + '_tests.csv', index=False)
    pd.DataFrame(perclass).round(4).to_csv(args.out + '_perclass.csv', index=False)
    pd.DataFrame(confusion).round(3).to_csv(args.out + '_confusion.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_colwidth', 70):
        print(t.round(4).to_string(index=False))
    if args.versus_full_bag and FULL_BAG in data:
        versus = []
        for name, b in versus_full_bag:
            if (name, b) not in data:
                continue
            res = paired_test(data[(name, b)], data[FULL_BAG], resamples_of, args.resamples)
            versus.append({'cohort': args.cohort, 'method': name, 'tiles': 'all' if b == 0 else 'own' if b is None else b,
                           'auroc_pooled': res['auroc_pooled'], 'auroc_pooled_full_bag': res['auroc_pooled_reference'],
                           **{c: res[c] for c in TEST_COLUMNS}})
        v = pd.DataFrame(versus)
        v['p_bootstrap_holm'] = holm(v.p_bootstrap)
        v['p_wilcoxon_holm'] = holm(v.p_wilcoxon)
        v.round(4).to_csv(args.out + '_vs_full_bag.csv', index=False)
        with pd.option_context('display.width', 250, 'display.max_colwidth', 70):
            print(v.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
