"""Wall-clock time of the inference of one slide for every method, from the slide file to the
prediction, split into stages.

Each method runs as it would on a new slide, with the tissue tiles of the slide known (the
20x tile grid of its feature file, and the 5x and 10x grids of the competitor inputs; the
tissue segmentation that makes them is shared by every method and timed apart): it opens the
slide, reads what it needs from it, encodes tiles with CONCH v1.5 as TRIDENT does (OpenSlide
reads from the closest pyramid level, the encoder's transforms, float16 on the GPU, batches of
64, or smaller so that each of the ``--workers`` reading processes has one) and classifies. The stages are

``open``           opening the slide
``thumbnail``      reading the 1024 px thumbnail (ixtli, attention sampling, the thumbnail
                   classifier)
``low_res``        reading the 16 px view at 1.25x of every tile (HDMIL)
``selector``       U-Net and sampling (ixtli), LIPN and its threshold (HDMIL), PriorNet on
                   every tile and its top K (ADMIL), CTransPath on every tile, CHIEF's attention
                   and its top K (EAGLE), the attention network and its draw (attention
                   sampling), random choice
``tile_read``      waiting for tiles: the reading the encoder does not hide; for ADMIL and EAGLE
                   also the read of every tile at 20x for their selector, resized to 224 px
``encoder``        CONCH v1.5 on the tiles read
``aggregator``     the MIL head (ZoomMIL's zoom steps included); the thumbnail classifier

and ``total`` is the wall-clock of the whole method. Every stage on the GPU is synchronised
before its clock stops. Before each method the slide file is dropped from the page cache
(``posix_fadvise``), so every method reads it cold from the file server. The models that
choose tiles are the trained fold-0 models (ixtli's U-Net and head, ZoomMIL, HDMIL's DMIN and
LIPN, ADMIL's PriorNet and students when they are all trained, and the attention-sampling model
trained at 64 tiles, at every budget), with the classes of the cohort; ``ZoomMIL k = 64`` is the
model trained at k = 16 zooming into 64 cells per level, 256 tiles at 20x, as it is evaluated
at 256 tiles; the full-bag heads only aggregate and keep random weights, which leaves their time
unchanged. The full bag is timed with ABMIL, and TransMIL's aggregator on the same features is
added as ``aggregator_transmil``. ``LRMIL proxy`` and ``LRMIL 10x`` encode every tile of the 5x
and of the 10x grid, as LRMIL's two students do, and aggregate with ABMIL. ``EAGLE k`` uses
CTransPath and CHIEF from ``--eagle-weights`` (``ctranspath.pth`` under ``fm_v1/ctranspath/``
and ``CHIEF_pretraining.pth``; CTransPath needs ``timm_ctp`` on the path) and the fold-0 MLP of
its budget.

One row per slide and method is appended to ``--out`` as soon as it is measured; slides and
methods already there are skipped, so a run can be resumed. A first slide warms the GPU and is
not recorded (``--warmup`` names the methods run on it). ``--only`` times some of the drawn slides,
so that the slides of a long CPU run go to separate jobs. ``--summary-of`` writes instead ``time_summary.csv`` from such per-slide files:
per cohort, device and method, the median of every stage and of the total, the mean and 90th
percentile of the total, and the median tiles; ``--summary-query`` keeps some of their rows.

Usage, with the Python of TRIDENT's environment, the package on the path and one GPU::

    CUDA_VISIBLE_DEVICES=1 taskset -c 0-2 python scripts/cost_time.py \\
        --cohort cohorts/tcga_brca_er/cohort.yaml --slides 30 --out time_brca.csv
    python scripts/cost_time.py --summary-of time_brca.csv time_camelyon17.csv --out time_summary.csv
    python scripts/cost_time.py --summary-of time_brca.csv time_brca_deploy256.csv \\
        --summary-query "device == 'cuda' and method in ['every tile', 'ixtli k = 256']" --out time_summary_deploy256.csv
"""
import argparse
import contextlib
import os
import sys
import time

import h5py
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiscale_coords import lowres_images  # noqa: E402

from ixtli import config  # noqa: E402
from ixtli_experiments.competitors.hdmil import DMIN, LIPN  # noqa: E402
from ixtli_experiments.competitors.zoommil import ZoomMIL  # noqa: E402
from ixtli.data.cohort import fold_slides, read_labels  # noqa: E402
from ixtli_experiments.data.multiscale import zoom_hierarchy  # noqa: E402
from ixtli.data.slides import read_thumbnail, thumbnail_tensor, tile_cells  # noqa: E402
from ixtli_experiments.evaluate.strategies import choose  # noqa: E402
from ixtli.models.heads import TransMIL, build_ixtli_head, restricted_softmax  # noqa: E402
from ixtli.models.mil import AttentionMIL, load_state  # noqa: E402
from ixtli.models.unet import build_unet  # noqa: E402
from ixtli.utils.openslide import openslide  # noqa: E402

METHODS = ('every tile', 'ixtli k = 64', 'ixtli k = 4', 'random k = 64', 'ZoomMIL k = 16', 'ZoomMIL k = 4',
           'HDMIL', 'LRMIL proxy', 'LRMIL 10x', 'thumbnail CNN', 'ADMIL k = 64', 'ADMIL k = 4',
           'attention sampling k = 64', 'attention sampling k = 4', 'EAGLE k = 256')
STAGES = ('open', 'thumbnail', 'low_res', 'selector', 'tile_read', 'encoder', 'aggregator')
D = 768                                  # CONCH v1.5 features; the classes come from the cohort


def drop_cache(path):
    """Evict a file from the page cache, so the next read comes from the file server."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


class Clock:
    """Seconds per stage; the GPU is synchronised at both ends of a stage."""

    def __init__(self, device):
        self.cuda = device.startswith('cuda')
        self.t = dict.fromkeys(STAGES, 0.0)

    def sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    @contextlib.contextmanager
    def stage(self, name):
        self.sync()
        t0 = time.perf_counter()
        yield
        self.sync()
        self.t[name] = self.t.get(name, 0.0) + time.perf_counter() - t0


def read_yaml(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def read_grid(path):
    with h5py.File(path, 'r') as f:
        return np.asarray(f['coords'][:]), dict(f['coords'].attrs)


class Bench:
    def __init__(self, args):
        from trident.patch_encoder_models.load import encoder_factory

        self.args, self.device = args, args.device
        self.cohort = config.load_cohort(args.cohort)
        C = self.cohort.n_classes
        root = config.output_root(args.output_root)
        run = lambda name: os.path.join(root, self.cohort.name, name)
        self.encoder = encoder_factory('conch_v15').to(self.device).eval()
        self.precision = self.encoder.precision if self.device.startswith('cuda') else torch.float32
        ix = read_yaml(os.path.join(run('ixtli_temp05_seed32'), 'run.yaml'))
        self.temperature, self.grid = ix.get('sample_temperature', 1.0), ix.get('grid_size', 336)
        self.unet = build_unet(ix.get('unet_arch', 'resnet34'), out_size=self.grid, pretrained=False)
        self.unet.load_state_dict(torch.load(os.path.join(run('ixtli_temp05_seed32'), 'checkpoints', 'unet_fold_0.pt'),
                                             map_location='cpu', weights_only=True))
        self.unet = self.unet.to(self.device).eval()
        self.head = load_state(build_ixtli_head(D, C, ix),
                               os.path.join(run('ixtli_temp05_seed32'), 'checkpoints', 'head_fold_0.pt')).to(self.device).eval()
        self.abmil = AttentionMIL(D, C).to(self.device).eval()
        self.transmil = TransMIL(D, C).to(self.device).eval()
        self.zoom = {}                           # by k zoomed; a k without a run uses the model trained at 16
        for k in (16, 4):
            m = ZoomMIL(D, C, k=k)
            m.load_state_dict(torch.load(os.path.join(run(f'zoommil_k{k}'), 'checkpoints', 'model_fold_0.pt'),
                                         map_location='cpu', weights_only=True))
            self.zoom[k] = m.to(self.device).eval()
        hd = read_yaml(os.path.join(run('hdmil'), 'run.yaml'))
        self.dmin = DMIN(D, C, hidden=hd['hidden'], attention_hidden=hd['attention_hidden'], dropout=hd['dropout'],
                         degree=hd['degree'], k_sample=hd['k_sample'], subtyping=hd['subtyping'],
                         tau=hd['tau'], threshold=hd['threshold'])
        self.dmin.load_state_dict(torch.load(os.path.join(run('hdmil'), 'checkpoints', 'dmin_fold_0.pt'),
                                             map_location='cpu', weights_only=True))
        self.dmin = self.dmin.to(self.device).eval()
        self.lipn = LIPN(C)
        self.lipn.load_state_dict(torch.load(os.path.join(run('hdmil'), 'checkpoints', 'lipn_fold_0.pt'),
                                             map_location='cpu', weights_only=True))
        self.lipn = self.lipn.to(self.device).eval()
        self.hd_threshold = hd['threshold']
        import torchvision
        self.cnn = torchvision.models.resnet34(num_classes=C).to(self.device).eval()
        self.prior, self.students = None, {}
        admil_budgets = sorted({64, 4} | {int(m.split('= ')[1]) for m in args.methods.split(',')
                                          if m.strip().startswith('ADMIL')}, reverse=True)
        admil_files = ['priornet_fold_0.pt'] + [f'student_k{k}_fold_0.pt' for k in admil_budgets]
        if all(os.path.exists(os.path.join(run('admil'), 'checkpoints', f)) for f in admil_files):
            from ixtli_experiments.competitors.admil import ABMIL as ADMILHead
            from ixtli_experiments.competitors.admil import PriorNet
            ad = read_yaml(os.path.join(run('admil'), 'run.yaml'))
            self.prior = PriorNet(pretrained=False, chunk=args.batch)
            self.prior.load_state_dict(torch.load(os.path.join(run('admil'), 'checkpoints', 'priornet_fold_0.pt'),
                                                  map_location='cpu', weights_only=True))
            self.prior = self.prior.to(self.device).eval()
            self.prior_transform = torchvision.transforms.Compose([torchvision.transforms.Resize(224),
                                                                   torchvision.transforms.PILToTensor()])
            for k in admil_budgets:
                m = ADMILHead(D, C, ad['hidden'], ad['dropout'])
                m.load_state_dict(torch.load(os.path.join(run('admil'), 'checkpoints', f'student_k{k}_fold_0.pt'),
                                             map_location='cpu', weights_only=True))
                self.students[k] = m.to(self.device).eval()
        # EAGLE: CTransPath on every tile, CHIEF's attention, and the MLP of each budget timed
        self.ctranspath, self.chief, self.eagle_mlp = None, None, {}
        eagle_budgets = sorted({int(m.split('= ')[1]) for m in args.methods.split(',')
                                if m.strip().startswith('EAGLE')}, reverse=True)
        if eagle_budgets:
            from trident.patch_encoder_models.model_zoo.ctranspath.ctran import ctranspath
            from ixtli_experiments.competitors.eagle import Classifier as EagleMLP
            from ixtli_experiments.competitors.eagle import load_chief
            if not args.eagle_weights:
                raise SystemExit('EAGLE needs --eagle-weights')
            ctp = ctranspath(img_size=224)
            ctp.head = torch.nn.Identity()
            state = torch.load(os.path.join(args.eagle_weights, 'fm_v1', 'ctranspath', 'ctranspath.pth'),
                               map_location='cpu', weights_only=True)['model']
            ctp.load_state_dict({k: v for k, v in state.items() if 'attn_mask' not in k}, strict=False)
            self.ctranspath = ctp.to(self.device).eval()
            self.ctp_transform = torchvision.transforms.Compose([
                torchvision.transforms.Resize(224), torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
            self.chief = load_chief(os.path.join(args.eagle_weights, 'CHIEF_pretraining.pth'), self.device)
            for k in eagle_budgets:
                m = EagleMLP(D, C)
                m.load_state_dict(torch.load(os.path.join(run('eagle'), 'checkpoints', f'mlp_k{k}_fold_0.pt'),
                                             map_location='cpu', weights_only=True))
                self.eagle_mlp[k] = m.to(self.device).eval()
        # attention sampling is its model trained at 64 tiles at every budget, as in the results
        self.sampling = None
        path = os.path.join(run('ats'), 'checkpoints', 'ats_k64_fold_0.pt')
        if os.path.exists(path):
            from ixtli_experiments.competitors.ats import ATS
            self.sampling = ATS(D, C)
            self.sampling.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            self.sampling = self.sampling.to(self.device).eval()

    # -- shared steps -------------------------------------------------------------------------
    def encode(self, wsi, coords, attrs, clock):
        """CONCH v1.5 features of the tiles at ``coords``, read as TRIDENT reads them."""
        from trident import WSIPatcherDataset
        if len(coords) == 0:
            return torch.zeros(0, D, device=self.device)
        patcher = wsi.create_patcher(patch_size=int(attrs['patch_size']), src_mag=float(attrs['level0_magnification']),
                                     dst_mag=float(attrs['target_magnification']), custom_coords=np.asarray(coords),
                                     coords_only=False, pil=True)
        # Batches small enough that every reader has one: a few tiles are read in parallel too.
        batch = min(self.args.batch, -(-len(coords) // max(1, self.args.workers)))
        loader = DataLoader(WSIPatcherDataset(patcher, self.encoder.eval_transforms), batch_size=batch,
                            num_workers=self.args.workers, shuffle=False, pin_memory=self.device.startswith('cuda'))
        out, it = [], iter(loader)
        while True:
            with clock.stage('tile_read'):
                try:
                    imgs, _ = next(it)
                except StopIteration:
                    break
            with clock.stage('encoder'), torch.inference_mode(), \
                    torch.autocast('cuda', dtype=self.precision, enabled=self.precision != torch.float32):
                out.append(self.encoder(imgs.to(self.device, non_blocking=True)).float())
        return torch.cat(out)

    def open(self, path, clock):
        from trident import OpenSlideWSI
        with clock.stage('open'):
            return OpenSlideWSI(slide_path=path, lazy_init=False)

    # -- methods -----------------------------------------------------------------------------
    def run(self, method, s, clock):
        """Tiles encoded per magnification by one method on one slide; the clock holds the time."""
        g20, a20 = s['grid20']
        wsi = self.open(s['wsi'], clock)
        n = {'tiles_5x': 0, 'tiles_10x': 0, 'tiles_20x': 0}
        with torch.inference_mode():
            if method == 'every tile':
                x = self.encode(wsi, g20, a20, clock)
                n['tiles_20x'] = len(g20)
                with clock.stage('aggregator'):
                    a, st = self.abmil.attend(x)
                    self.abmil.pool_with_aux(a, st)
                t0 = time.perf_counter()
                self.transmil(x)
                clock.sync()
                s['aggregator_transmil'] = time.perf_counter() - t0
            elif method.startswith(('ixtli', 'random')):
                k = int(method.split('= ')[1])
                rng = np.random.default_rng(32)
                if method.startswith('ixtli'):
                    with clock.stage('thumbnail'):
                        thumb, level0 = read_thumbnail(self.cohort, s['slide_id'], 1024)
                    with clock.stage('selector'):
                        smap = self.unet(thumbnail_tensor(thumb, self.device))[0, 0].float().cpu().numpy()
                        gx, gy = tile_cells(g20, level0, self.grid)
                        idx = choose('selector_sample', k, len(g20), rng, smap[gy, gx].astype(np.float64),
                                     g20, self.temperature)
                else:
                    with clock.stage('selector'):
                        idx = choose('random', k, len(g20), rng)
                x = self.encode(wsi, g20[np.sort(idx)], a20, clock)
                n['tiles_20x'] = len(idx)
                with clock.stage('aggregator'):
                    a, st = self.head.attend(x)
                    self.head.pool_with_aux(a, st)
            elif method.startswith('ZoomMIL'):
                n.update(self.zoommil(int(method.split('= ')[1]), wsi, s, clock))
            elif method == 'HDMIL':
                n.update(self.hdmil(wsi, s, clock))
            elif method.startswith('ADMIL'):
                n.update(self.admil(int(method.split('= ')[1]), wsi, s, clock))
            elif method.startswith('attention sampling'):
                n.update(self.attention_sampling(int(method.split('= ')[1]), wsi, s, clock))
            elif method.startswith('EAGLE'):
                n.update(self.eagle(int(method.split('= ')[1]), wsi, s, clock))
            elif method in ('LRMIL proxy', 'LRMIL 10x'):
                mag = 10 if method == 'LRMIL 10x' else 5
                grid, attrs = s[f'grid{mag}']
                x = self.encode(wsi, grid, attrs, clock)
                n[f'tiles_{mag}x'] = len(grid)
                with clock.stage('aggregator'):
                    a, st = self.abmil.attend(x)
                    self.abmil.pool_with_aux(a, st)
            elif method == 'thumbnail CNN':
                with clock.stage('thumbnail'):
                    thumb, _ = read_thumbnail(self.cohort, s['slide_id'], 1024)
                with clock.stage('aggregator'):
                    x = thumbnail_tensor(thumb, self.device)
                    self.cnn((x - x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
                             / x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        return n

    def zoommil(self, k, wsi, s, clock):
        """ZoomMIL's inference on a slide: every 5x cell, then the children of the k cells and
        of the k 10x tiles it zooms into, each read and encoded only once chosen; a k without a
        trained model zooms with the model trained at k = 16."""
        m = self.zoom[k] if k in self.zoom else self.zoom[16]
        (g5, a5), (g10, a10), (g20, a20) = s['grid5'], s['grid10'], s['grid20']
        rows10, rows20 = s['hierarchy']
        x1 = self.encode(wsi, g5, a5, clock)
        with clock.stage('aggregator'):
            h1 = m.project[0](x1)
            m1 = torch.softmax(m.attention[0](h1), dim=0) @ h1
            sel1 = torch.topk(torch.softmax(m.zoom_attention[0](h1), dim=0), min(k, len(g5))).indices.cpu().numpy()
            r10 = rows10[np.sort(sel1)]                                       # [k1, 4]
        have10 = r10.reshape(-1) >= 0
        x2 = torch.zeros(r10.size, D, device=self.device)
        x2[torch.from_numpy(have10)] = self.encode(wsi, g10[r10.reshape(-1)[have10]], a10, clock)
        with clock.stage('aggregator'):
            w2 = torch.from_numpy(have10).float().to(self.device)
            h2 = m.project[1](x2)
            m2 = restricted_softmax(m.attention[1](h2), w2) @ h2
            sel2 = torch.topk(restricted_softmax(m.zoom_attention[1](h2), w2), min(k, len(w2))).indices.cpu().numpy()
            r20 = rows20[np.sort(sel1)].reshape(-1, 4, 4)[np.sort(sel2) // 4, np.sort(sel2) % 4]   # [k2, 4]
        have20 = r20.reshape(-1) >= 0
        x3 = torch.zeros(r20.size, D, device=self.device)
        x3[torch.from_numpy(have20)] = self.encode(wsi, g20[r20.reshape(-1)[have20]], a20, clock)
        with clock.stage('aggregator'):
            w3 = torch.from_numpy(have20).float().to(self.device)
            h3 = m.project[2](x3)
            m3 = restricted_softmax(m.attention[2](h3), w3) @ h3
            m.classifier(m1 + m2 + m3)
        return {'tiles_5x': len(g5), 'tiles_10x': int(have10.sum()), 'tiles_20x': int(have20.sum())}

    def hdmil(self, wsi, s, clock):
        """HDMIL's inference: LIPN on the 1.25x view of every tile, then DMIN on the tiles its
        masks keep, the only ones read and encoded at 20x."""
        g20, a20 = s['grid20']
        with clock.stage('low_res'):
            slide = openslide.OpenSlide(s['wsi'])
            images = lowres_images(slide, g20, int(a20['patch_size_level0']), float(a20['level0_magnification']))
        with clock.stage('selector'):
            masks = (torch.sigmoid(self.lipn(torch.from_numpy(images).to(self.device))) > self.hd_threshold)
            keep = masks.any(dim=1).cpu().numpy()
        x = self.encode(wsi, g20[keep], a20, clock)
        with clock.stage('aggregator'):
            A, h = self.dmin.attend(x)
            self.dmin.pool(A, h, masks[torch.from_numpy(keep).to(self.device)].float())
        return {'tiles_20x': int(keep.sum())}


    def admil(self, k, wsi, s, clock):
        """ADMIL's inference: PriorNet on the image of every tile, read at 20x and resized to
        224 px, then the K tiles of highest score read again and encoded, and the student of that
        budget. The second read costs a few seconds against the read of every tile."""
        from trident import WSIPatcherDataset
        g20, a20 = s['grid20']
        patcher = wsi.create_patcher(patch_size=int(a20['patch_size']), src_mag=float(a20['level0_magnification']),
                                     dst_mag=float(a20['target_magnification']), custom_coords=np.asarray(g20),
                                     coords_only=False, pil=True)
        batch = min(self.args.batch, -(-len(g20) // max(1, self.args.workers)))
        loader = DataLoader(WSIPatcherDataset(patcher, self.prior_transform), batch_size=batch,
                            num_workers=self.args.workers, shuffle=False, pin_memory=self.device.startswith('cuda'))
        scores, it = [], iter(loader)
        while True:
            with clock.stage('tile_read'):
                try:
                    imgs, _ = next(it)
                except StopIteration:
                    break
            with clock.stage('selector'), torch.inference_mode(), \
                    torch.autocast('cuda', dtype=torch.float16, enabled=self.device.startswith('cuda')):
                scores.append(self.prior(imgs.to(self.device, non_blocking=True)).float())
        with clock.stage('selector'):
            idx = torch.topk(torch.cat(scores), min(k, len(g20))).indices.sort().values.cpu().numpy()
        x = self.encode(wsi, g20[idx], a20, clock)
        with clock.stage('aggregator'):
            self.students[k](x)
        return {'tiles_20x': int(len(idx))}

    def eagle(self, k, wsi, s, clock):
        """EAGLE's inference: CTransPath on the image of every tile, read at 20x and resized to
        224 px, CHIEF's attention logits and the K tiles of highest logit read again and encoded,
        and the MLP on the mean of their features."""
        from trident import WSIPatcherDataset
        g20, a20 = s['grid20']
        patcher = wsi.create_patcher(patch_size=int(a20['patch_size']), src_mag=float(a20['level0_magnification']),
                                     dst_mag=float(a20['target_magnification']), custom_coords=np.asarray(g20),
                                     coords_only=False, pil=True)
        batch = min(self.args.batch, -(-len(g20) // max(1, self.args.workers)))
        loader = DataLoader(WSIPatcherDataset(patcher, self.ctp_transform), batch_size=batch,
                            num_workers=self.args.workers, shuffle=False, pin_memory=self.device.startswith('cuda'))
        feats, it = [], iter(loader)
        while True:
            with clock.stage('tile_read'):
                try:
                    imgs, _ = next(it)
                except StopIteration:
                    break
            with clock.stage('selector'), torch.inference_mode():
                feats.append(self.ctranspath(imgs.to(self.device, non_blocking=True)).float())
        with clock.stage('selector'):
            logits = self.chief(torch.cat(feats))
            idx = torch.topk(logits, min(k, len(g20))).indices.sort().values.cpu().numpy()
        x = self.encode(wsi, g20[idx], a20, clock)
        with clock.stage('aggregator'):
            self.eagle_mlp[k](x.mean(0, keepdim=True))
        return {'tiles_20x': int(len(idx))}

    def attention_sampling(self, k, wsi, s, clock):
        """Attention sampling's inference: the attention network on the 1024 px thumbnail, the
        tile distribution from it, one draw of k tiles without replacement, the k tiles read in
        grid order and encoded, and the linear classifier on their expected feature, the features
        in the order drawn."""
        from ixtli_experiments.competitors import ats
        g20, a20 = s['grid20']
        model, size = self.sampling, ats.RECIPE['thumbnail']
        with clock.stage('thumbnail'):
            thumb, level0 = read_thumbnail(self.cohort, s['slide_id'], size)
        with clock.stage('selector'):
            blocks = ats.tile_blocks(g20, int(a20['patch_size_level0']), level0, size)
            mask = torch.from_numpy(ats.tissue_mask(blocks, size)).to(self.device)
            logit_map = model.attention(thumbnail_tensor(thumb, self.device))[0]
            p = ats.tile_probabilities(logit_map, torch.from_numpy(blocks).to(self.device), ats.RECIPE['smooth'], mask)
            gen = torch.Generator(device=self.device).manual_seed(32)
            idx = ats.sample_without_replacement(p, min(k, p.numel()), gen)
            order = idx.cpu().numpy()
            read = np.argsort(order, kind='stable')               # the tiles are read in grid order
        x = self.encode(wsi, g20[order[read]], a20, clock)
        with clock.stage('aggregator'):
            x = x[torch.from_numpy(np.argsort(read)).to(x.device)]  # back to the order drawn
            model.classifier(ats.expected_without_replacement(p[idx].unsqueeze(0), x.float().unsqueeze(0))[0])
        return {'tiles_20x': len(order)}


def summarize(paths, out, query=None):
    """``time_summary.csv`` from per-slide files: per cohort, device and method, the median of
    every stage and of the total, the mean and 90th percentile of the total, the median tiles;
    ``query`` (pandas) keeps some of the rows."""
    df = pd.concat([pd.read_csv(p) for p in paths])
    if query:
        df = df.query(query)
    rows = []
    for (cohort, device, method), g in df.groupby(['cohort', 'device', 'method'], sort=False):
        rows.append({'cohort': cohort, 'device': device, 'gpu': g.gpu.iloc[0], 'method': method, 'slides': len(g),
                     'median_tiles_20x': g.n_tiles_20x.median(), 'total_s_median': round(g.total_s.median(), 3),
                     **{f'{st}_s_median': round(g[f'{st}_s'].median(), 3) for st in STAGES},
                     'total_s_mean': round(g.total_s.mean(), 2), 'total_s_p90': round(g.total_s.quantile(0.9), 2),
                     'tiles_20x_median': g.tiles_20x.median()})
    pd.DataFrame(rows).to_csv(out, index=False)
    print(pd.DataFrame(rows)[['cohort', 'device', 'method', 'slides', 'total_s_median']].to_string(index=False))


def slide_inputs(cohort, slide):
    s = {'slide_id': slide.slide_id, 'wsi': cohort.slide_path('wsi', slide.slide_id),
         'grid20': read_grid(slide.features)}
    competitors = getattr(cohort, 'competitors', None) or {}
    if 'features_5x' in competitors:
        s['grid5'] = read_grid(cohort.competitor_path('features_5x', slide.slide_id))
        s['grid10'] = read_grid(cohort.competitor_path('features_10x', slide.slide_id))
        s['hierarchy'] = zoom_hierarchy(s['grid5'][0], s['grid10'][0], s['grid20'][0],
                                        int(s['grid20'][1]['patch_size_level0']))
    return s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cohort', default=None, help='cohort file with the competitors block')
    p.add_argument('--out', required=True, help='CSV the rows are appended to (or the summary written)')
    p.add_argument('--summary-of', nargs='+', default=None, help='per-slide CSVs to summarise into --out')
    p.add_argument('--summary-query', default=None, help="rows of them summarised, e.g. \"device == 'cuda'\"")
    p.add_argument('--fold', type=int, default=0, help='fold whose test slides are timed and whose models are used')
    p.add_argument('--slides', type=int, default=30, help='test slides drawn at random (seed 32)')
    p.add_argument('--only', type=int, nargs='+', default=None,
                   help='positions among the drawn slides to time (from 0), the others skipped; one job per slide')
    p.add_argument('--warmup', default=None,
                   help='methods run on the warm-up slide (default: the timed ones); on the CPU a cheap one '
                        'spares a second run of the full bag')
    p.add_argument('--methods', default=','.join(METHODS))
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=2, help='tile reading processes')
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--output-root', default=None)
    p.add_argument('--eagle-weights', default=None,
                   help='directory with fm_v1/ctranspath/ctranspath.pth and CHIEF_pretraining.pth (EAGLE)')
    args = p.parse_args(argv)
    if args.summary_of:
        return summarize(args.summary_of, args.out, args.summary_query)
    if not args.cohort:
        p.error('--cohort is required')
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    torch.set_num_threads(max(1, args.workers))
    bench = Bench(args)
    slides = fold_slides(bench.cohort, args.fold, ['test'], read_labels(bench.cohort))
    rng = np.random.default_rng(32)
    order = rng.permutation(len(slides))
    warm, chosen = slides[order[0]], [slides[i] for i in order[1:1 + args.slides]]
    if args.only is not None:
        chosen = [chosen[i] for i in args.only]
    warmup = [m.strip() for m in args.warmup.split(',') if m.strip()] if args.warmup else methods
    done = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(zip(prev.slide_id, prev.method, prev.device))
    print(f'{bench.cohort.name}: {len(chosen)} test slides of fold {args.fold}, methods {methods}, '
          f'device {args.device} ({torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu"}), '
          f'{args.workers} readers', flush=True)
    s = slide_inputs(bench.cohort, warm)
    for method in warmup:                                    # warm-up, not recorded
        bench.run(method, s, Clock(args.device))
    gpu = torch.cuda.get_device_name(0) if args.device.startswith('cuda') else 'cpu'
    for slide in chosen:
        s = slide_inputs(bench.cohort, slide)
        for method in methods:
            if (slide.slide_id, method, args.device) in done:
                continue
            drop_cache(s['wsi'])
            clock = Clock(args.device)
            t0 = time.perf_counter()
            n = bench.run(method, s, clock)
            clock.sync()
            total = time.perf_counter() - t0
            row = {'cohort': bench.cohort.name, 'slide_id': slide.slide_id, 'method': method, 'device': args.device,
                   'gpu': gpu, 'readers': args.workers, 'n_tiles_20x': len(s['grid20'][0]), **n,
                   **{f'{k}_s': round(v, 3) for k, v in clock.t.items()},
                   'aggregator_transmil_s': round(s.pop('aggregator_transmil', np.nan), 3), 'total_s': round(total, 3)}
            pd.DataFrame([row]).to_csv(args.out, mode='a', header=not os.path.exists(args.out), index=False)
            print(f"{slide.slide_id[:24]:24s} {method:16s} {total:8.1f} s  "
                  + '  '.join(f'{k} {v:.1f}' for k, v in clock.t.items() if v > 0.05), flush=True)


if __name__ == '__main__':
    main()
