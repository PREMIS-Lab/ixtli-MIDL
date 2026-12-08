"""The competitor models: multiscale hierarchy, ZoomMIL's zoom and selection, HDMIL's layers."""
import numpy as np
import torch

from ixtli_experiments.competitors.hdmil import DMIN, LIPN, ChebyKANLayer, union_rate
from ixtli_experiments.competitors.zoommil import PerturbedTopK, ZoomMIL
from ixtli_experiments.data.multiscale import child_table, coarser_grid, zoom_hierarchy


def grid_tiles(rng, n, side=24, step=8):
    """n distinct 20x tiles on a grid of the given step, sorted by x and then y."""
    cells = rng.choice(side * side, n, replace=False)
    coords = np.stack([cells % side, cells // side], 1) * step
    return coords[np.lexsort((coords[:, 1], coords[:, 0]))]


def test_zoom_hierarchy():
    rng = np.random.default_rng(0)
    step = 8
    c20 = grid_tiles(rng, 150, step=step)
    c10, _ = coarser_grid(c20, step, 2)
    c5, _ = coarser_grid(c20, step, 4)
    rows10, rows20 = zoom_hierarchy(c5, c10, c20, step)
    assert rows10.shape == (len(c5), 4) and rows20.shape == (len(c5), 16)
    assert sorted(rows20[rows20 >= 0].tolist()) == list(range(len(c20))), 'each 20x tile once'
    assert sorted(rows10[rows10 >= 0].tolist()) == list(range(len(c10))), 'each 10x cell once'
    for m, (x, y) in enumerate(c5):
        for p in range(4):
            px, py = x + (p % 2) * 2 * step, y + (p // 2) * 2 * step
            r = rows10[m, p]
            assert (r >= 0) == any((c10 == (px, py)).all(1))
            for q in range(4):
                tx, ty = px + (q % 2) * step, py + (q // 2) * step
                t = rows20[m, 4 * p + q]
                assert (t >= 0) == any((c20 == (tx, ty)).all(1))
                if t >= 0:
                    assert tuple(c20[t]) == (tx, ty)
    assert (child_table(c10, 2 * step, c20, step).max(1) >= 0).all()


def test_grids_anchored_per_region():
    """Tiles of two regions on grids with different remainders modulo the tile side give, for
    each region, the cells of the origin-anchored grid shifted by the region's offset."""
    rng = np.random.default_rng(1)
    step = 8
    parts = [grid_tiles(rng, 60, side=12, step=step), grid_tiles(rng, 50, side=12, step=step)]
    shifts = [np.array([3, 5]), np.array([6 * 4 * step + 6, 7])]   # remainders (3, 5) and (6, 7)
    c20 = np.concatenate([p + s for p, s in zip(parts, shifts)])
    c10, _ = coarser_grid(c20, step, 2)
    c5, _ = coarser_grid(c20, step, 4)
    expected10 = [coarser_grid(p, step, 2)[0] + s for p, s in zip(parts, shifts)]
    assert sorted(map(tuple, c10)) == sorted(map(tuple, np.concatenate(expected10)))
    rows10, rows20 = zoom_hierarchy(c5, c10, c20, step)
    assert sorted(rows20[rows20 >= 0].tolist()) == list(range(len(c20))), 'each 20x tile once'
    assert sorted(rows10[rows10 >= 0].tolist()) == list(range(len(c10))), 'each 10x cell once'
    for m, t in np.argwhere(rows20 >= 0):
        p, q = divmod(t, 4)
        corner = c5[m] + [(p % 2) * 2 * step + (q % 2) * step, (p // 2) * 2 * step + (q // 2) * step]
        assert tuple(c20[rows20[m, t]]) == tuple(corner)


def test_perturbed_topk():
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(30), 0).requires_grad_()
    s = PerturbedTopK.apply(p, 5, 100, 1e-6)
    hard = torch.topk(p, 5).indices.sort().values
    assert torch.equal(s, torch.nn.functional.one_hot(hard, 30).float()), 'small noise gives the top k'
    s = PerturbedTopK.apply(p, 5, 100, 0.05)
    assert torch.allclose(s.sum(1), torch.ones(5))
    (s * torch.randn(5, 30)).sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def random_bag(n5, d, missing=0.2):
    x1 = torch.randn(n5, d)
    w2 = (torch.rand(n5, 4) > missing).float()
    w2[:, 0] = 1
    w3 = (torch.rand(n5, 16) > missing).float() * w2.repeat_interleave(4, 1)
    w3[:, ::4] = w2                                      # every existing 10x cell has a 20x tile
    x2 = torch.randn(n5, 4, d) * w2[..., None]
    x3 = torch.randn(n5, 16, d) * w3[..., None]
    return x1, x2, x3, w2, w3


def test_zoommil_ignores_missing_children():
    torch.manual_seed(0)
    model = ZoomMIL(12, 3, k=4).eval()
    x1, x2, x3, w2, w3 = random_bag(20, 12)
    with torch.no_grad():
        logits, used = model(x1, x2, x3, w2, w3)
        noisy = model(x1, x2 + torch.randn_like(x2) * (1 - w2)[..., None],
                      x3 + torch.randn_like(x3) * (1 - w3)[..., None], w2, w3)[0]
    assert logits.shape == (1, 3)
    assert torch.allclose(logits, noisy, atol=1e-6), 'features of missing children are never read'
    assert used['tiles_10x'] <= 16 and used['tiles_20x'] <= 16
    # Fewer 5x cells than k, and training with the perturbed top-k.
    model.train()
    logits, _ = model(*random_bag(3, 12))
    logits.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_chebyshev_layer():
    layer = ChebyKANLayer(1, 1, degree=5)
    x = torch.linspace(-2, 2, 11).unsqueeze(1)
    t = torch.tanh(x)
    for n in range(6):
        with torch.no_grad():
            layer.coefficients.zero_()
            layer.coefficients[0, 0, n] = 1.0
            assert torch.allclose(layer(x), torch.cos(n * torch.arccos(t)), atol=1e-5)


def test_dmin_masks_and_loss():
    torch.manual_seed(0)
    dmin = DMIN(12, 3, k_sample=4, subtyping=True, degree=4)
    x = torch.randn(30, 12)
    loss, logits, parts = dmin.training_loss(x, torch.tensor([2]), mask_ratio=0.6)
    loss.backward()
    assert torch.isfinite(loss) and logits.shape == (1, 3) and 0 <= parts['keep_rate'] <= 1
    dmin.eval()
    with torch.no_grad():
        A, h = dmin.attend(x)
        keep = torch.zeros(30, 3)
        keep[:10] = 1
        assert torch.allclose(dmin.pool(A, h, keep), dmin.pool(A[:10], h[:10]), atol=1e-5)
    # The keep rate is the union over every class, not over the first two.
    masks = torch.zeros(4, 3)
    masks[0, 0] = masks[1, 1] = masks[2, 2] = 1
    assert union_rate(masks).item() == 0.75


def test_lipn_shapes():
    lipn = LIPN(3).eval()
    images = torch.randint(0, 255, (7, 16, 16, 3), dtype=torch.uint8)
    with torch.no_grad():
        assert lipn(images).shape == (7, 3)


def test_dmin_on_gpu():
    if not torch.cuda.is_available():
        return
    dmin = DMIN(12, 2, k_sample=4, degree=4).cuda()
    loss, _, _ = dmin.training_loss(torch.randn(30, 12, device='cuda'),
                                    torch.tensor([1], device='cuda'), mask_ratio=0.6)
    loss.backward()
    assert torch.isfinite(loss)


def test_admil_sample_and_top_rows():
    from ixtli_experiments.competitors.admil import top_rows, training_sample

    rng = np.random.default_rng(0)
    a = rng.normal(size=100)
    rows = training_sample(a, 20, rng)
    assert len(rows) == 20 and len(set(rows)) == 20 and (np.diff(rows) > 0).all()
    assert set(np.argsort(-a)[:10]) <= set(rows), 'the tiles of highest attention are in the sample'
    assert (training_sample(a[:15], 20, rng) == np.arange(15)).all()
    assert set(top_rows(a, 5)) == set(np.argsort(-a)[:5])
    assert (top_rows(a[:3], 5) == np.arange(3)).all()


def test_admil_losses_and_models():
    from ixtli_experiments.competitors.admil import ABMIL, PriorNet, prior_loss

    torch.manual_seed(0)
    a = torch.randn(50)
    assert prior_loss(a, a).abs() < 1e-6
    assert prior_loss(torch.randn(50), a) > 0
    logits, att = ABMIL(16, 3, hidden=8)(torch.randn(40, 16))
    assert logits.shape == (3,) and att.shape == (40,)
    net = PriorNet(pretrained=False, chunk=3).train()
    images = torch.randint(0, 256, (5, 3, 32, 32), dtype=torch.uint8)
    scores = net(images)
    assert scores.shape == (5,)
    prior_loss(scores, a[:5]).backward()
    assert all(torch.isfinite(q.grad).all() for q in net.parameters() if q.grad is not None)
    net.eval()
    with torch.no_grad():
        assert torch.allclose(net(images), torch.cat([net(images[:3]), net(images[3:])]), atol=1e-5)


def test_tile_jpegs_round_trip(tmp_path):
    import sys

    import h5py
    from PIL import Image

    sys.path.insert(0, 'scripts')
    from tile_jpegs import tile_jpegs

    from ixtli_experiments.competitors.admil import decode, read_jpegs

    class Slide:
        level_downsamples = (1.0, 4.0)

        def read_region(self, xy, level, size):
            return Image.new('RGBA', size, (xy[0] % 256, xy[1] % 256, 100, 255))

    coords = np.array([[0, 0], [512, 0], [0, 512]])
    jpeg, offsets = tile_jpegs(Slide(), coords, 512, 256, 64, 95)
    path = tmp_path / 'tiles.h5'
    with h5py.File(path, 'w') as f:
        f.create_dataset('jpeg', data=jpeg)
        f.create_dataset('offsets', data=offsets)
    images = decode(read_jpegs(path), 'cpu')
    assert images.shape == (3, 3, 64, 64)
    assert abs(int(images[1, 0].float().mean()) - 0) < 4 and abs(int(images[1, 2].float().mean()) - 100) < 4
    assert torch.equal(decode(read_jpegs(path, [2]), 'cpu')[0], images[2])


def test_priornet_running_statistics_per_bag():
    from ixtli_experiments.competitors.admil import PriorNet

    torch.manual_seed(0)
    images = torch.randint(0, 256, (12, 3, 32, 32), dtype=torch.uint8)
    whole, chunked = PriorNet(pretrained=False, chunk=12).train(), PriorNet(pretrained=False, chunk=4).train()
    chunked.load_state_dict(whole.state_dict())
    whole(images).sum().backward()
    chunked(images).sum().backward()
    a, b = whole.batch_norms[0], chunked.batch_norms[0]
    drift = lambda m: (m.running_mean - 0).abs().mean()  # noqa: E731
    assert abs(float(drift(a)) - float(drift(b))) < 0.25 * float(drift(a)), 'one bag moves the statistics as one batch'


def test_ats_expectation_exact():
    """The released estimator without replacement, by exact enumeration of the ordered draws: its
    value is unbiased, and its gradient with respect to the features is the derivative of its
    value. Its gradient with respect to the attention is the released one, used as is."""
    import itertools

    from ixtli_experiments.competitors.ats import ExpectedWithoutReplacement

    torch.manual_seed(0)
    n, k, d = 6, 3, 4
    p = torch.softmax(torch.randn(n), 0).double()
    f = torch.randn(n, d).double()
    mean = torch.zeros(d, dtype=torch.float64)
    for seq in itertools.permutations(range(n), k):
        idx = torch.tensor(seq)
        a = p[idx]
        prob = float(torch.prod(a / (1 - torch.cumsum(a, 0) + a)))
        w = torch.full((1, k), 1.0 / k, dtype=torch.float64)
        feats = f[idx].unsqueeze(0).clone().requires_grad_()
        z = ExpectedWithoutReplacement.apply(w, a.unsqueeze(0), feats)
        mean += prob * z[0].detach()
        g = torch.randn(1, d, dtype=torch.float64)
        (gf,) = torch.autograd.grad((z * g).sum(), feats)
        pm = (1 - torch.cumsum(a, 0) + a).unsqueeze(0)
        direct = (w.unsqueeze(-1) * (torch.cumsum(a.unsqueeze(0).unsqueeze(-1) * feats, 1)
                                     - a.unsqueeze(0).unsqueeze(-1) * feats
                                     + pm.unsqueeze(-1) * feats)).sum(1)
        (gd,) = torch.autograd.grad((direct * g).sum(), feats)
        assert torch.allclose(gf, gd), 'feature gradient is the derivative of the value'
    assert torch.allclose(mean, p @ f), 'the expectation is unbiased'


def test_ats_tile_probabilities_and_step():
    from ixtli_experiments.competitors.ats import ATS, entropy_regularizer, tile_blocks, tile_probabilities, tissue_mask

    torch.manual_seed(0)
    coords = np.array([[0, 0], [512, 0], [0, 512], [1536, 1024]])
    blocks_np = tile_blocks(coords, 512, (2048, 2048), 64)
    blocks = torch.from_numpy(blocks_np)
    mask = torch.from_numpy(tissue_mask(blocks_np, 64))
    assert blocks[:, 2:].min() >= 1 and (blocks[:, :2] < 64).all()
    assert int(mask.sum()) == int((blocks[:, 2] * blocks[:, 3]).sum())
    logit_map = torch.randn(64, 64)
    p = tile_probabilities(logit_map, blocks, 0.0, mask)
    assert torch.allclose(p.sum(), torch.tensor(1.0))
    # Each tile carries the softmax mass of its own pixels, over the pixels of the tissue tiles.
    pix = [logit_map[y:y + h, x:x + w].reshape(-1) for x, y, w, h in blocks.tolist()]
    mass = torch.stack([torch.logsumexp(v, 0) for v in pix])
    assert torch.allclose(p, torch.softmax(mass, 0), atol=1e-6)
    # Logits far above the tissue on the background change nothing.
    far = logit_map.masked_fill(~mask, 5000.0)
    assert torch.allclose(tile_probabilities(far, blocks, 0.0, mask), p, atol=1e-6)
    model = ATS(16, 2, channels=4)
    bag = torch.randn(4, 16).half()
    maps = model.attention(torch.rand(1, 3, 64, 64))
    logits, q = model.slide(maps[0], blocks, mask, bag, 2, 1e-5)
    loss = torch.nn.functional.cross_entropy(logits[None], torch.tensor([1])) + entropy_regularizer(q, 0.01, 1e-6)
    loss.backward()
    assert all(torch.isfinite(prm.grad).all() for prm in model.parameters())
    assert model.attention.net[0].weight.grad.abs().sum() > 0, 'the gradient reaches the attention network'


def test_eagle_chief_and_mlp(tmp_path):
    from ixtli_experiments.competitors.eagle import RECIPE, ChiefAttention, fit, load_chief, one_cycle, top_tiles

    names = set(ChiefAttention().state_dict())
    assert {'attention_net.0.weight', 'attention_net.3.attention_a.0.weight', 'attention_net.3.attention_b.0.weight',
            'attention_net.3.attention_c.weight'} <= names
    state = {**ChiefAttention().state_dict(), 'classifiers.weight': torch.zeros(2, 512)}
    torch.save(state, tmp_path / 'chief.pth')
    chief = load_chief(tmp_path / 'chief.pth', 'cpu')
    logits = chief(torch.randn(30, 768))
    assert logits.shape == (30,)
    assert set(top_tiles(logits, 5).tolist()) == set(torch.argsort(logits, descending=True)[:5].tolist())
    assert len(top_tiles(logits[:3], 5)) == 3

    lr_max, div, div_final = RECIPE['lr_max'], RECIPE['div'], RECIPE['div_final']
    assert np.isclose(one_cycle(0, lr_max / div, lr_max, lr_max / div_final), lr_max / div)
    assert np.isclose(one_cycle(0.25, lr_max / div, lr_max, lr_max / div_final), lr_max)
    assert np.isclose(one_cycle(1, lr_max / div, lr_max, lr_max / div_final), lr_max / div_final)
    assert np.isclose(one_cycle(0.25, *RECIPE['moms']), 0.85)

    torch.manual_seed(0)
    y = torch.randint(0, 2, (80,))
    x = torch.randn(80, 16) + 2 * y[:, None]
    model = fit(x[:60], y[:60], x[60:], y[60:], 2, 0, tmp_path / 'mlp.pt', tmp_path / 'mlp.csv', 'test')
    history = np.genfromtxt(tmp_path / 'mlp.csv', delimiter=',', names=True)
    assert RECIPE['patience'] < len(history) <= RECIPE['epochs']
    with torch.no_grad():
        loss = torch.nn.functional.cross_entropy(model(x[60:]), y[60:]).item()
    assert np.isclose(loss, history['val_loss'].min(), atol=1e-5), 'the model of lowest validation loss is kept'
    assert (tmp_path / 'mlp.pt').exists()


def test_lesion_overlap_dice():
    from ixtli_experiments.evaluate.lesion_overlap import dice_at_size, max_dice

    inside = np.array([1, 1, 0, 0, 0, 0], dtype=bool)
    assert dice_at_size(np.array([5., 4, 3, 2, 1, 0]), inside) == 1.0
    assert dice_at_size(np.array([0., 1, 2, 3, 4, 5]), inside) == 0.0
    # A tie at the cut: one place for three tied tiles, one of them in the lesion.
    assert np.isclose(dice_at_size(np.array([5., 1, 1, 1, 0, 0]), inside), (1 + 1 / 3) / 2)
    # Every tile at one score: the expected Dice is the lesion fraction, the chance level.
    assert np.isclose(dice_at_size(np.zeros(6), inside), inside.mean())
    assert max_dice(np.array([5., 0, 4, 0, 0, 0]), inside) == max(2 * 1 / (1 + 2), 2 * 1 / (2 + 2), 2 * 2 / (6 + 2))
