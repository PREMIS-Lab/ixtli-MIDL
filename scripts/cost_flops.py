"""GFLOPs of the inference of one slide for every method: each component counted once, then
combined with the tiles each method reads per slide.

The FLOPs are those of PyTorch's counter (``torch.utils.flop_counter``): two per multiply-add
of the matrix products, convolutions and attention, the convention of the field; elementwise
operations, normalisations and softmaxes are left out, so the haematoxylin map of the thumbnail
counts zero. Three steps:

``encoders`` (in TRIDENT's environment, with ``timm_ctp`` on the path for CTransPath)
    One forward pass of each tile encoder at its input size: CONCH v1.5 (448 px), H-optimus-0,
    Virchow2 and CTransPath, the tile encoder of EAGLE's selection (224 px).
``components`` (in this package's environment)
    The U-Net on the 1024 px thumbnail, the thumbnail classifier (ResNet-34 on the same
    thumbnail), HDMIL's LIPN on one 16 px view at 1.25x, ADMIL's PriorNet on one 224 px tile,
    the attention network of attention sampling on the 1024 px thumbnail, CHIEF's attention
    network on one CTransPath feature (EAGLE's selection), and every aggregator
    (ADMIL's student, the linear classifier of attention sampling and EAGLE's MLP, which reads
    one mean feature, included) as a function of
    the tiles it reads: measured at several bag sizes and fitted, linear in the tiles (quadratic
    for TransMIL; for ZoomMIL, in the 5x cells at each k of ``--zoommil-k``, 16 and 4 by default,
    64 for its model trained at 16 deployed at 256 tiles).
``combine``
    Per test slide and method, from ``scripts/cost_counts.py``: the encoder passes times one
    CONCH v1.5 pass, plus the thumbnail network (the U-Net, the attention network of attention
    sampling or the thumbnail classifier), the low-resolution views, PriorNet's view of
    every tile, CTransPath's and CHIEF's view of every tile (EAGLE) and the aggregator at the
    slide's own numbers. Writes ``<out>_per_slide.csv`` and ``<out>.csv`` (mean, median
    and 90th percentile of the GFLOPs per method, and the fraction of the full bag).

Usage::

    PYTHONPATH=/path/to/TRIDENT python scripts/cost_flops.py encoders --conch-weights conch_v15.bin \\
        --out cost/encoders.json
    PYTHONPATH=src python scripts/cost_flops.py components --out cost/components.json
    PYTHONPATH=src python scripts/cost_flops.py components --zoommil-k 16,4,64 --out cost/components_deploy256.json
    PYTHONPATH=src python scripts/cost_flops.py combine --encoders cost/encoders.json \\
        --components cost/components.json --counts cost/tcga_brca_er_counts_per_slide.csv \\
        --out cost/tcga_brca_er_flops
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

SIZES = (500, 1000, 2000, 4000)          # bag sizes at which the aggregators are counted
FEATURE_DIM, N_CLASSES = 768, 2


def flops(fn, *inputs):
    if isinstance(fn, torch.nn.Module):
        # Parameters fed to a submodule as inputs (an attention pooler's query) must not
        # require gradients under no_grad, or the counter's module hooks fail.
        fn.requires_grad_(False)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        fn(*inputs)
    return counter.get_total_flops()


def encoders(args):
    import timm
    from trident.patch_encoder_models.model_zoo.conchv1_5.conchv1_5 import create_model_from_pretrained
    out = {}
    model, _ = create_model_from_pretrained(checkpoint_path=args.conch_weights, img_size=448)
    out['CONCH v1.5'] = {'input_px': 448, 'gflops': flops(model.eval(), torch.zeros(1, 3, 448, 448)) / 1e9}
    model = timm.create_model('vit_giant_patch14_reg4_dinov2', pretrained=False, img_size=224, num_classes=0,
                              init_values=1e-5, dynamic_img_size=False)
    out['H-optimus-0'] = {'input_px': 224, 'gflops': flops(model.eval(), torch.zeros(1, 3, 224, 224)) / 1e9}
    model = timm.create_model('vit_huge_patch14_224', pretrained=False, img_size=224, init_values=1e-5,
                              num_classes=0, reg_tokens=4, mlp_ratio=5.3375, global_pool='', dynamic_img_size=True,
                              mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    out['Virchow2'] = {'input_px': 224, 'gflops': flops(model.eval(), torch.zeros(1, 3, 224, 224)) / 1e9}
    from trident.patch_encoder_models.model_zoo.ctranspath.ctran import ctranspath
    model = ctranspath(img_size=224)
    model.head = torch.nn.Identity()
    out['CTransPath'] = {'input_px': 224, 'gflops': flops(model.eval(), torch.zeros(1, 3, 224, 224)) / 1e9}
    return out


def head_flops(head, n, dim=FEATURE_DIM):
    x = torch.zeros(n, dim)

    def run(x):
        a, state = head.attend(x)
        head.pool_with_aux(a, state)
    return flops(run, x)


def fit(sizes, values, degree):
    """Coefficients of a polynomial in the tiles, lowest power first."""
    return [float(c) for c in np.polynomial.polynomial.polyfit(sizes, values, degree)]


def components(args):
    import torchvision
    from ixtli_experiments.competitors.admil import ABMIL as ADMILHead
    from ixtli_experiments.competitors.admil import PriorNet
    from ixtli_experiments.competitors.ats import ATS, expected_without_replacement
    from ixtli_experiments.competitors.eagle import ChiefAttention
    from ixtli_experiments.competitors.eagle import Classifier as EagleMLP
    from ixtli_experiments.competitors.hdmil import DMIN, LIPN
    from ixtli_experiments.competitors.zoommil import ZoomMIL
    from ixtli.models.heads import ACMIL, CLAMMB, DSMIL, DTFDMIL, TransMIL
    from ixtli.models.mil import CLAMSB, AttentionMIL
    from ixtli.models.unet import build_unet
    out = {}
    unet = build_unet('resnet34', out_size=336, pretrained=False).eval()
    out['U-Net (1024 px thumbnail)'] = flops(unet, torch.zeros(1, 3, 1024, 1024)) / 1e9
    cnn = torchvision.models.resnet34(num_classes=N_CLASSES).eval()
    out['thumbnail CNN (1024 px)'] = flops(cnn, torch.zeros(1, 3, 1024, 1024)) / 1e9
    lipn = LIPN(N_CLASSES).eval()
    out['LIPN (one 16 px view)'] = flops(lipn, torch.zeros(1000, 16, 16, 3, dtype=torch.uint8)) / 1000 / 1e9
    prior = PriorNet(pretrained=False).eval()
    out['PriorNet (one 224 px tile)'] = flops(prior, torch.zeros(1, 3, 224, 224, dtype=torch.uint8)) / 1e9
    sampling = ATS(FEATURE_DIM, N_CLASSES).eval()
    out['attention network (1024 px thumbnail)'] = flops(sampling.attention, torch.zeros(1, 3, 1024, 1024)) / 1e9
    out['CHIEF attention (one tile)'] = flops(ChiefAttention().eval(), torch.zeros(1000, FEATURE_DIM)) / 1000 / 1e9
    heads = {'ABMIL gated': AttentionMIL(FEATURE_DIM, N_CLASSES), 'CLAM-SB': CLAMSB(FEATURE_DIM, N_CLASSES),
             'CLAM-MB': CLAMMB(FEATURE_DIM, N_CLASSES), 'DSMIL': DSMIL(FEATURE_DIM, N_CLASSES),
             'ACMIL': ACMIL(FEATURE_DIM, N_CLASSES), 'DTFD-MIL': DTFDMIL(FEATURE_DIM, N_CLASSES),
             'TransMIL': TransMIL(FEATURE_DIM, N_CLASSES)}
    aggregators = {}
    for name, head in heads.items():
        head.eval()
        values = [head_flops(head, n) / 1e9 for n in SIZES]
        aggregators[name] = fit(SIZES, values, 2 if name == 'TransMIL' else 1)
    dmin = DMIN(FEATURE_DIM, N_CLASSES).eval()

    def run_dmin(x):
        A, h = dmin.attend(x)
        dmin.pool(A, h, torch.ones_like(A))
    aggregators['HDMIL DMIN'] = fit(SIZES, [flops(run_dmin, torch.zeros(n, FEATURE_DIM)) / 1e9 for n in SIZES], 1)
    student = ADMILHead(FEATURE_DIM, N_CLASSES).eval()
    aggregators['ADMIL ABMIL'] = fit(SIZES, [flops(student, torch.zeros(n, FEATURE_DIM)) / 1e9 for n in SIZES], 1)

    def expected_and_linear(x):
        p = torch.full((1, len(x)), 1.0 / len(x))
        sampling.classifier(expected_without_replacement(p, x.unsqueeze(0))[0])
    aggregators['EAGLE MLP'] = [flops(EagleMLP(FEATURE_DIM, N_CLASSES).eval(), torch.zeros(1, FEATURE_DIM)) / 1e9]
    aggregators['attention sampling linear'] = fit(
        SIZES, [flops(expected_and_linear, torch.zeros(n, FEATURE_DIM)) / 1e9 for n in SIZES], 1)
    for k in (int(k) for k in args.zoommil_k.split(',')):
        zoom = ZoomMIL(FEATURE_DIM, N_CLASSES, k=k).eval()
        values = [flops(zoom, torch.zeros(n, FEATURE_DIM), torch.zeros(n, 4, FEATURE_DIM),
                        torch.zeros(n, 16, FEATURE_DIM)) / 1e9 for n in SIZES]
        aggregators[f'ZoomMIL k = {k} (in the 5x cells)'] = fit(SIZES, values, 1)
    out['aggregators'] = aggregators
    return out


def poly(c, n):
    return sum(ci * n ** i for i, ci in enumerate(c))


def combine(args):
    import pandas as pd
    enc = json.load(open(args.encoders))
    comp = json.load(open(args.components))
    E = enc[args.encoder]['gflops']
    agg, U, R, L = comp['aggregators'], comp['U-Net (1024 px thumbnail)'], comp['thumbnail CNN (1024 px)'], comp['LIPN (one 16 px view)']
    P = comp.get('PriorNet (one 224 px tile)', 0.0)
    A = comp.get('attention network (1024 px thumbnail)', 0.0)
    T = enc.get('CTransPath', {}).get('gflops', 0.0) + comp.get('CHIEF attention (one tile)', 0.0)
    df = pd.read_csv(args.counts)
    rows = []
    for r in df.to_dict('records'):
        m, n, k20 = r['method'], r['n_tiles_20x'], r['passes_20x']
        parts = {'encoder': r['passes'] * E, 'thumbnail': 0.0, 'low_resolution': 0.0, 'selector': 0.0, 'aggregator': 0.0}
        if m.startswith('every tile'):
            # The seven full-bag models read the same tiles; only the aggregator differs.
            for head in ('ABMIL gated', 'CLAM-SB', 'CLAM-MB', 'DSMIL', 'ACMIL', 'DTFD-MIL', 'TransMIL'):
                rows.append({**r, **parts, 'method': f'every tile, {head}', 'aggregator': poly(agg[head], n)})
            continue
        if m.startswith(('ixtli', 'haematoxylin', 'random')):
            parts['aggregator'] = poly(agg['ABMIL gated'], k20)
            parts['thumbnail'] = U if m.startswith('ixtli') else 0.0
        elif m.startswith('attention oracle'):
            k = int(m.split('= ')[1])
            parts['aggregator'] = poly(agg['ABMIL gated'], n) + poly(agg['ABMIL gated'], min(k, n))
        elif m == 'thumbnail CNN':
            parts['thumbnail'] = R
        elif m.startswith('LRMIL'):
            parts['aggregator'] = poly(agg['ABMIL gated'], r['passes_5x'] + r['passes_10x'])
        elif m.startswith('ZoomMIL'):
            k = int(m.split('= ')[1])
            parts['aggregator'] = poly(agg[f'ZoomMIL k = {k} (in the 5x cells)'], r['passes_5x'])
        elif m.startswith('HDMIL'):
            parts['low_resolution'] = r['views_1.25x'] * L
            parts['aggregator'] = poly(agg['HDMIL DMIN'], k20)
        elif m.startswith('ADMIL'):
            parts['selector'] = r['views_20x'] * P
            parts['aggregator'] = poly(agg['ADMIL ABMIL'], k20)
        elif m.startswith('EAGLE'):
            # CTransPath and CHIEF on every tile; the mean of the k features is left out, as
            # every elementwise operation, and the MLP reads that one vector.
            parts['selector'] = r['views_20x'] * T
            parts['aggregator'] = poly(agg['EAGLE MLP'], k20)
        elif m.startswith('attention sampling'):
            parts['thumbnail'] = A
            parts['aggregator'] = poly(agg['attention sampling linear'], k20)
        rows.append({**r, **parts})
    out = pd.DataFrame(rows)
    out['gflops'] = out[['encoder', 'thumbnail', 'low_resolution', 'selector', 'aggregator']].sum(axis=1)
    out.to_csv(args.out + '_per_slide.csv', index=False)
    full = out[out.method == 'every tile, ABMIL gated']['gflops'].mean()
    summary = []
    for method in dict.fromkeys(out.method):
        g = out[out.method == method]
        summary.append({'method': method, 'slides': len(g),
                        **{f'{c}_mean': round(g[c].mean(), 2) for c in ('encoder', 'thumbnail', 'low_resolution', 'selector', 'aggregator')},
                        'gflops_mean': round(g.gflops.mean(), 1), 'gflops_median': round(g.gflops.median(), 1),
                        'gflops_p90': round(g.gflops.quantile(0.9), 1),
                        'fraction_of_full_bag': round(g.gflops.mean() / full, 5)})
    s = pd.DataFrame(summary)
    s.to_csv(args.out + '.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 100):
        print(s.to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    for name in ('encoders', 'components'):
        s = sub.add_parser(name)
        s.add_argument('--out', required=True, help='JSON to write')
        if name == 'encoders':
            s.add_argument('--conch-weights', required=True, help="CONCH v1.5 checkpoint (TRIDENT's conch_v15.bin)")
        else:
            s.add_argument('--zoommil-k', default='16,4', help="ZoomMIL's k at which its aggregator is counted")
    c = sub.add_parser('combine')
    c.add_argument('--encoders', required=True)
    c.add_argument('--components', required=True)
    c.add_argument('--counts', required=True, help='per-slide counts of scripts/cost_counts.py')
    c.add_argument('--encoder', default='CONCH v1.5')
    c.add_argument('--out', required=True, help='output path without extension')
    args = p.parse_args(argv)
    if args.command == 'combine':
        return combine(args)
    result = (encoders if args.command == 'encoders' else components)(args)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
