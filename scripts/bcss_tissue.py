"""Which tissue the selections choose, against the pathologists' regions of BCSS on TCGA-BRCA.

BCSS (Amgad et al., Bioinformatics 2019) annotates one region of interest in each of 151
TCGA-BRCA slides, every pixel labelled by pathologists and medical students and curated by senior
pathologists: tumor, stroma, lymphocytic infiltrate, necrosis and 17 other classes. The masks are read as published (``<bcss>/masks``, one PNG per
region, named by its slide and its corner in level-0 pixels, ``<bcss>/roiBounds.csv`` for its
extent); a mask has one pixel per level-0 pixel at 40x and two per side at 20x.

Every 20x tile of the cohort's feature file that lies wholly inside a region is labelled with
the class group that covers most of it: tumor (tumor, DCIS, angioinvasion), stroma,
inflammatory (lymphocytic infiltrate, plasma cells, other immune infiltrate), necrosis
(necrosis or debris) and other (every remaining class), the grouping of the BCSS paper; a tile
more than 10% outside the region or on the classes ``exclude`` and ``undetermined``, or whose
largest group covers less than half of it, is left out. Each slide is read with the models of
the fold whose test partition holds it, and each method chooses its 20x tiles by its own
inference rule:

- ixtli: ``--draws`` draws of k tiles from the fold's U-Net scores at the run's sampling
  temperature (``ixtli_experiments.evaluate.strategies.choose``, ``selector_sample``);
- attention top-k: the k tiles of highest attention of the full-bag ABMIL (``abmil_nodropout``),
  which reads every tile to choose;
- random tiles: each tile is drawn with probability k / N, so the expected count of a group is
  its labelled tiles times k / N;
- ZoomMIL (runs ``zoommil_k16`` and ``zoommil_k4``): the 20x tiles under the k 10x cells it
  selects among the 10x children of the k 5x cells it selects, the one-hot top-k of its
  evaluation;
- HDMIL (run ``hdmil``): the tiles whose LIPN score passes the run's threshold for at least
  one class, the tiles DMIN pools;
- ADMIL (run ``admil``): the k tiles of highest PriorNet score, from its saved scores;
- attention sampling (run ``ats``): ``--draws`` draws of k tiles from the tile distribution of
  its model trained at k = 64, the model the paper evaluates at both budgets.

The competitors need the cohort file with the ``competitors`` block; a competitor whose run is
missing is left out. For each method the labelled tiles it chooses are counted by group,
pooled over the slides (every draw counted, divided by the draws): their share of the labelled
tiles chosen, and the enrichment of each group, its count over the count that the same number
of random tiles would draw (the labelled tiles of the group times the tiles chosen over N), each
with a 95% interval from ``--resamples`` resamples of the slides (one slide per patient in
BCSS).

Writes ``<out>_bcss.csv`` (one row per method and group) and prints it.

Usage, with the Python of this package and one GPU::

    python scripts/bcss_tissue.py --cohort cohorts/tcga_brca_er/cohort.yaml \\
        --bcss /data/BCSS --out "$IXTLI_OUTPUT/stats/tcga_brca_er"
"""
import argparse
import os
import sys

import h5py
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from ixtli import config
from ixtli_experiments.competitors import ats as ats_lib
from ixtli_experiments.competitors.admil import score_path, top_rows
from ixtli_experiments.competitors.common import read_features
from ixtli_experiments.competitors.hdmil import LIPN
from ixtli_experiments.competitors.zoommil import build_model as build_zoommil
from ixtli.data.cohort import fold_slides, read_labels
from ixtli_experiments.data.multiscale import zoom_hierarchy
from ixtli.data.slides import FeatureStore, ThumbnailCache, read_coords, thumbnail_tensor, tile_cells
from ixtli_experiments.evaluate.strategies import choose
from ixtli.models.heads import restricted_softmax
from ixtli.models.mil import CLAMSB, load_state
from ixtli.models.unet import build_unet

Image.MAX_IMAGE_PIXELS = None
GROUPS = {'tumor': (1, 19, 20), 'stroma': (2,), 'inflammatory': (3, 10, 11), 'necrosis': (4,),
          'other': (5, 6, 8, 9, 12, 13, 14, 16, 17, 18, 21)}
IGNORED = (0, 7, 15)                               # outside the region, exclude, undetermined
SELECTOR_RUN, FULL_RUN = 'ixtli_temp05_seed32', 'abmil_nodropout'


def regions(bcss, slide_ids):
    """BCSS regions of the cohort's slides: one row per region with its slide id and mask path."""
    roi = pd.read_csv(os.path.join(bcss, 'roiBounds.csv')).rename(columns={'Unnamed: 0': 'name'})
    roi['name'] = roi['name'].str.strip()

    def match(name):
        case, dx = name.rsplit('-', 1)
        found = [s for s in slide_ids if s.startswith(f'{case}-01Z-00-{dx}.')]
        return found[0] if found else None

    roi['slide_id'] = roi['name'].map(match)
    roi['mask'] = [os.path.join(bcss, 'masks', f'{r.name}_xmin{r.xmin}_ymin{r.ymin}.png') for r in roi.itertuples()]
    return roi[roi.slide_id.notna()].reset_index(drop=True)


def label_tiles(coords, size0, r):
    """Rows of the tiles wholly inside the region and their group index, -1 where unlabelled."""
    mask = np.asarray(Image.open(r.mask))
    sx = mask.shape[1] / (r.xmax - r.xmin)
    sy = mask.shape[0] / (r.ymax - r.ymin)
    lut = np.full(256, -1, dtype=np.int64)
    for g, codes in enumerate(GROUPS.values()):
        lut[list(codes)] = g
    inside = np.flatnonzero((coords[:, 0] >= r.xmin) & (coords[:, 1] >= r.ymin)
                            & (coords[:, 0] + size0 <= r.xmax) & (coords[:, 1] + size0 <= r.ymax))
    rows, groups = [], []
    for i in inside:
        x0, y0 = int(round((coords[i, 0] - r.xmin) * sx)), int(round((coords[i, 1] - r.ymin) * sy))
        patch = mask[y0:y0 + int(round(size0 * sy)), x0:x0 + int(round(size0 * sx))]
        if np.isin(patch, IGNORED).mean() > 0.1:
            continue
        counts = np.bincount(lut[patch[~np.isin(patch, IGNORED)]] + 1, minlength=len(GROUPS) + 1)[1:]
        if counts.max() < 0.5 * patch.size:
            continue
        rows.append(i)
        groups.append(int(counts.argmax()))
    return np.array(rows, dtype=np.int64), np.array(groups, dtype=np.int64)


def zoommil_rows(model, cohort, slide_id, coords, size0, device):
    """Rows of the 20x tiles ZoomMIL reads at inference: the 20x children of the 10x cells of
    its second top-k, taken among the 10x children of the 5x cells of its first."""
    f10, c10, _ = read_features(cohort.competitor_path('features_10x', slide_id))
    f5, c5, _ = read_features(cohort.competitor_path('features_5x', slide_id))
    rows10, rows20 = zoom_hierarchy(c5, c10, coords, size0)
    x2 = f10[np.maximum(rows10, 0)]
    x2[rows10 < 0] = 0
    x1 = torch.from_numpy(f5).to(device).float()
    x2 = torch.from_numpy(x2).to(device).float()
    w2 = torch.from_numpy((rows10 >= 0).astype(np.float32)).to(device)
    with torch.no_grad():
        h1 = model.project[0](x1)
        p1 = torch.softmax(model.zoom_attention[0](h1), dim=0)
        i1 = torch.topk(p1, min(model.k, p1.numel())).indices.sort().values
        h2 = model.project[1](x2[i1].reshape(-1, x2.shape[-1]))
        p2 = restricted_softmax(model.zoom_attention[1](h2), w2[i1].reshape(-1))
        i2 = torch.topk(p2, min(model.k, p2.numel())).indices.sort().values
    rows = rows20[i1.cpu().numpy()].reshape(-1, 4)[i2.cpu().numpy()].reshape(-1)
    return rows[rows >= 0]


class Models:
    """The models of every method for one fold, loaded on first use; a missing run is left out."""

    def __init__(self, cohort, root, run, device):
        self.cohort, self.root, self.run, self.device = cohort, root, run, device
        self.folds, self.threshold = {}, None

    def path(self, run, *parts):
        return os.path.join(self.root, self.cohort.name, run, *parts)

    def of(self, k):
        if k in self.folds:
            return self.folds[k]
        cohort, device, m = self.cohort, self.device, {}
        unet = build_unet(self.run.get('unet_arch', 'resnet34'), out_size=self.run.get('grid_size', 336),
                          pretrained=False)
        unet.load_state_dict(torch.load(self.path(SELECTOR_RUN, 'checkpoints', f'unet_fold_{k}.pt'),
                                        map_location='cpu', weights_only=True))
        m['unet'] = unet.to(device).eval()
        m['abmil'] = load_state(CLAMSB(cohort.feature_dim, cohort.n_classes, dropout=0.0),
                                self.path(FULL_RUN, 'checkpoints', f'clam_fold_{k}.pt')).to(device).eval()
        has = bool(getattr(cohort, 'competitors', None))
        for z in (16, 4):
            ckpt = self.path(f'zoommil_k{z}', 'checkpoints', f'model_fold_{k}.pt')
            if has and os.path.exists(ckpt):
                with open(self.path(f'zoommil_k{z}', 'run.yaml')) as fh:
                    zrun = yaml.safe_load(fh)
                model = build_zoommil(cohort, zrun, zrun['k'])
                model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
                m[f'zoommil_k{z}'] = model.to(device).eval()
        ckpt = self.path('hdmil', 'checkpoints', f'lipn_fold_{k}.pt')
        if has and os.path.exists(ckpt):
            with open(self.path('hdmil', 'run.yaml')) as fh:
                self.threshold = yaml.safe_load(fh)['threshold']
            lipn = LIPN(cohort.n_classes)
            lipn.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
            m['hdmil'] = lipn.to(device).eval()
        ckpt = self.path('ats', 'checkpoints', f'ats_k64_fold_{k}.pt')
        if os.path.exists(ckpt):
            model = ats_lib.ATS(cohort.feature_dim, cohort.n_classes, ats_lib.RECIPE['channels'])
            model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
            m['ats'] = model.to(device).eval()
        self.folds[k] = m
        return m


def tally(where, draws, n_groups):
    """Labelled tiles chosen by group and tiles chosen, each averaged over the draws."""
    got, taken = np.zeros(n_groups), 0
    for chosen in draws:
        g = where[np.asarray(chosen, dtype=np.int64)]
        got += np.bincount(g[g >= 0], minlength=n_groups)
        taken += len(chosen)
    return got / len(draws), taken / len(draws)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', required=True)
    p.add_argument('--bcss', required=True, help='BCSS folder: roiBounds.csv and masks/')
    p.add_argument('--out', required=True, help='output path without extension')
    p.add_argument('--budgets', default='64,4')
    p.add_argument('--draws', type=int, default=30)
    p.add_argument('--resamples', type=int, default=1000)
    p.add_argument('--seed', type=int, default=32)
    p.add_argument('--limit', type=int, default=None, help='first slides only, for a test')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--output-root', default=None)
    args = p.parse_args(argv)
    budgets = [int(b) for b in args.budgets.split(',')]
    cohort = config.load_cohort(args.cohort)
    root = config.output_root(args.output_root)
    labels = read_labels(cohort)
    with open(os.path.join(root, cohort.name, SELECTOR_RUN, 'run.yaml')) as fh:
        run = yaml.safe_load(fh)
    temperature, grid, size = run.get('sample_temperature', 1.0), run.get('grid_size', 336), run.get('thumbnail_size', 1024)
    slides = {s.slide_id: (k, s) for k in range(10) for s in fold_slides(cohort, k, ['test'], labels)}
    test_fold = {sid: k for sid, (k, _) in slides.items()}
    roi = regions(args.bcss, list(test_fold))
    if args.limit:
        roi = roi.head(args.limit)
    print(f'{len(roi)} BCSS regions on slides of {cohort.name}', flush=True)
    store = FeatureStore(cohort)
    thumbs = ThumbnailCache(cohort, config.cache_dir(root, cohort), size)
    asize = ats_lib.RECIPE['thumbnail']
    ats_thumbs = ThumbnailCache(cohort, config.cache_dir(root, cohort), asize)
    models = Models(cohort, root, run, args.device)
    n_groups = len(GROUPS)
    per_slide = []
    for r in roi.itertuples():
        k_fold = test_fold[r.slide_id]
        m = models.of(k_fold)
        coords, _ = read_coords(cohort, r.slide_id)
        coords = np.asarray(coords, dtype=np.int64)
        with h5py.File(cohort.coords_path(r.slide_id), 'r') as f:
            size0 = int(f['coords'].attrs['patch_size_level0'])
        rows, groups = label_tiles(coords, size0, r)
        if not len(rows):
            print(f'  {r.slide_id[:23]}: no labelled tile', flush=True)
            continue
        n = len(coords)
        where = np.full(n, -1, dtype=np.int64)
        where[rows] = groups
        labelled = np.bincount(groups, minlength=n_groups)
        rng = np.random.default_rng([args.seed, k_fold, len(per_slide)])
        gen = torch.Generator(device=args.device).manual_seed(args.seed + 1000 * k_fold + len(per_slide))
        thumb, level0 = thumbs.get(r.slide_id)
        with torch.no_grad():
            smap = m['unet'](thumbnail_tensor(thumb, args.device))[0, 0].cpu().numpy()
            attention, _ = m['abmil'].attend(store.tensor(slides[r.slide_id][1].features, args.device))
        gx, gy = tile_cells(coords, level0, grid)
        scores = smap[gy, gx].astype(np.float64)
        attention = attention.cpu().numpy().astype(np.float64)
        chosen = {}                                    # method -> draws, each an array of rows
        for k in budgets:
            chosen[f'ixtli_k{k}'] = [choose('selector_sample', k, n, rng, scores, coords, temperature)
                                     for _ in range(args.draws)]
            chosen[f'attention_topk_k{k}'] = [np.argsort(attention)[::-1][:k]]
        for z in (16, 4):
            if f'zoommil_k{z}' in m:
                chosen[f'zoommil_k{z}'] = [zoommil_rows(m[f'zoommil_k{z}'], cohort, r.slide_id, coords, size0,
                                                        args.device)]
        if 'hdmil' in m:
            with h5py.File(cohort.competitor_path('images_1.25x', r.slide_id), 'r') as f:
                images = torch.from_numpy(f['images'][:]).to(args.device)
            with torch.no_grad():
                keep = (torch.sigmoid(m['hdmil'](images)) > models.threshold).any(1)
            chosen['hdmil_threshold'] = [np.flatnonzero(keep.cpu().numpy())]
        prior_file = score_path(models.path('admil'), r.slide_id)
        if os.path.exists(prior_file):
            with h5py.File(prior_file, 'r') as f:
                prior = f[f'fold_{k_fold}'][:] if f'fold_{k_fold}' in f else None
            if prior is not None and len(prior) == n:
                for k in budgets:
                    chosen[f'admil_k{k}'] = [top_rows(prior, k)]
        if 'ats' in m:
            athumb, alevel0 = ats_thumbs.get(r.slide_id)
            blocks = ats_lib.tile_blocks(coords, size0, alevel0, asize)
            mask = torch.from_numpy(ats_lib.tissue_mask(blocks, asize)).to(args.device)
            image = torch.from_numpy(np.ascontiguousarray(athumb)).permute(2, 0, 1).float().div(255.0)[None]
            with torch.no_grad():
                logit_map = m['ats'].attention(image.to(args.device))[0]
                prob = ats_lib.tile_probabilities(logit_map, torch.from_numpy(blocks).to(args.device),
                                                  ats_lib.RECIPE['smooth'], mask)
                for k in budgets:
                    chosen[f'ats_k{k}'] = [ats_lib.sample_without_replacement(prob, min(k, n), gen).cpu().numpy()
                                           for _ in range(args.draws)]
        rec = {'slide_id': r.slide_id, 'labelled': labelled}
        for k in budgets:
            expected = labelled * min(k, n) / n
            rec[f'random_k{k}'] = (expected, expected, min(k, n))
        for method, draws in chosen.items():
            got, taken = tally(where, draws, n_groups)
            rec[method] = (got, labelled * taken / n, taken)
        per_slide.append(rec)
        print(f'  {r.slide_id[:23]} fold {k_fold}: {n} tiles, {len(rows)} labelled '
              f'({", ".join(f"{name} {c}" for name, c in zip(GROUPS, labelled))}); tumor/labelled chosen: '
              + ', '.join(f'{meth} {v[0][0]:.1f}/{v[0].sum():.1f}' for meth, v in rec.items()
                          if meth not in ('slide_id', 'labelled')), flush=True)

    names = list(GROUPS)
    methods = list(dict.fromkeys(meth for s in per_slide for meth in s if meth not in ('slide_id', 'labelled')))
    out = []
    rng = np.random.default_rng(args.seed)
    for method in methods:
        have = [s for s in per_slide if method in s]
        got = np.array([s[method][0] for s in have])
        ref = np.array([s[method][1] for s in have])
        taken = np.array([s[method][2] for s in have])
        resamples = [rng.integers(0, len(have), len(have)) for _ in range(args.resamples)]
        share_boot = np.array([got[i].sum(0) / max(got[i].sum(), 1e-12) for i in resamples])
        enrich_boot = np.array([got[i].sum(0) / np.maximum(ref[i].sum(0), 1e-12) for i in resamples])
        share = got.sum(0) / max(got.sum(), 1e-12)
        enrich = got.sum(0) / np.maximum(ref.sum(0), 1e-12)
        for g, name in enumerate(names):
            out.append({'method': method, 'group': name, 'slides': len(have),
                        'labelled_tiles': int(sum(s['labelled'][g] for s in have)),
                        'chosen_per_slide': taken.mean(), 'labelled_chosen_per_slide': got.sum(1).mean(),
                        'share': share[g], 'share_ci_low': np.percentile(share_boot[:, g], 2.5),
                        'share_ci_high': np.percentile(share_boot[:, g], 97.5), 'enrichment': enrich[g],
                        'enrichment_ci_low': np.percentile(enrich_boot[:, g], 2.5),
                        'enrichment_ci_high': np.percentile(enrich_boot[:, g], 97.5)})
    df = pd.DataFrame(out)
    with pd.option_context('display.width', 220, 'display.max_rows', 200):
        print(df.round(3).to_string(index=False))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    df.round(4).to_csv(args.out + '_bcss.csv', index=False)
    print(f'-> {args.out}_bcss.csv')


if __name__ == '__main__':
    sys.exit(main())
