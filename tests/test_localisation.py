"""Lesion localisation: annotation parsing, tile labels, and the command line on a synthetic cohort."""
import csv
import os

import h5py
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from PIL import Image

from ixtli_experiments.evaluate import localisation
from ixtli.models.mil import CLAMSB, AttentionMIL
from ixtli.models.unet import build_unet

DIM, SIZE, SIDE = 16, 512, 32


def square(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def write_asap(path, polygons):
    """ASAP annotation file with one polygon per ``(group, vertices)``, vertices in reverse order."""
    lines = ['<?xml version="1.0"?>', '<ASAP_Annotations>', '\t<Annotations>']
    for i, (group, vertices) in enumerate(polygons):
        lines.append(f'\t\t<Annotation Name="Annotation {i}" Type="Polygon" '
                     f'PartOfGroup="{group}" Color="#F4FA58">')
        lines.append('\t\t\t<Coordinates>')
        for order, (x, y) in reversed(list(enumerate(vertices))):
            lines.append(f'\t\t\t\t<Coordinate Order="{order}" X="{x}" Y="{y}" />')
        lines += ['\t\t\t</Coordinates>', '\t\t</Annotation>']
    lines += ['\t</Annotations>', '\t<AnnotationGroups>']
    for group in sorted({g for g, _ in polygons}):
        lines.append(f'\t\t<Group Name="{group}" PartOfGroup="None" Color="#FF0000">'
                     '<Attributes /></Group>')
    lines += ['\t</AnnotationGroups>', '</ASAP_Annotations>']
    path.write_text('\n'.join(lines))
    return str(path)


def grid_coords(size, side):
    xs = np.arange(0, size, side)
    return np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)


def test_read_annotation(tmp_path):
    path = write_asap(tmp_path / 'a.xml', [('Tumor', square(10, 20, 110, 220)),
                                           ('Exclusion', square(40, 60, 50, 70)),
                                           ('Tumor', [(0, 0), (5, 5)])])
    lesions, exclusions = localisation.read_annotation(path)
    assert len(lesions) == 1 and len(exclusions) == 1, 'polygons below three vertices are dropped'
    np.testing.assert_allclose(lesions[0], square(10, 20, 110, 220))
    lesions, exclusions = localisation.read_annotation(
        write_asap(tmp_path / 'b.xml', [('_0', square(0, 0, 9, 9)), ('_1', square(0, 0, 9, 9)),
                                        ('_2', square(1, 1, 2, 2))]))
    assert len(lesions) == 2 and len(exclusions) == 1
    with pytest.raises(ValueError, match='unknown group'):
        localisation.read_annotation(write_asap(tmp_path / 'c.xml', [('Stroma', square(0, 0, 9, 9))]))


def test_tile_labels(tmp_path):
    """Tiles of 512 px on a lattice; a lesion of 2000 px with a hole over one tile centre."""
    coords = grid_coords(4096, 512)
    lesion, hole = square(1000, 1000, 3000, 3000), square(1700, 1700, 1900, 1900)
    path = write_asap(tmp_path / 's.xml', [('Tumor', lesion), ('Exclusion', hole)])
    lesions, exclusions = localisation.read_annotation(path)
    fraction, centre = localisation.tile_lesion_fraction(coords, 512, lesions, exclusions)

    mid = coords + 256
    expected = ((mid > 1000) & (mid < 3000)).all(1) & ~((mid > 1700) & (mid < 1900)).all(1)
    assert expected.sum() == 15
    np.testing.assert_array_equal(centre, expected)

    def at(x, y):
        return int(np.flatnonzero((coords[:, 0] == x) & (coords[:, 1] == y))[0])

    assert fraction[at(1024, 1024)] == 1.0
    assert fraction[at(0, 0)] == 0.0
    assert abs(fraction[at(2560, 1536)] - (3000 - 2560) / 512) < 0.04
    assert abs(fraction[at(1536, 1536)] - (1 - 200 ** 2 / 512 ** 2)) < 0.04
    assert 0 < fraction[at(512, 512)] < 0.02, 'a corner of 24 x 24 px'

    inside, area = localisation.label_tiles(coords, 512, path, rule='centre')
    np.testing.assert_array_equal(inside, expected)
    true_area = (2000 ** 2 - 200 ** 2) / (len(coords) * 512 ** 2)
    assert abs(area - true_area) < 0.01 * true_area + 1e-3
    any_overlap, overlap_area = localisation.label_tiles(coords, 512, path)
    assert overlap_area == area, 'the area does not depend on the rule'
    assert any_overlap.sum() == 25, 'tiles 2 to 6 along each axis'
    assert any_overlap[at(512, 512)] and not any_overlap[at(0, 0)]
    assert any_overlap[at(1536, 1536)] and not inside[at(1536, 1536)]
    half, _ = localisation.label_tiles(coords, 512, path, area_fraction=0.5)
    assert half[at(1536, 1536)] and not half[at(512, 512)]

    fraction, centre = localisation.tile_lesion_fraction(coords, 512, [], [])
    assert not centre.any() and not fraction.any()


def test_score_draws():
    inside = np.array([True, False, False, True])
    precision, hit = localisation.score_draws(inside, [np.array([0, 3]), np.array([1, 2]),
                                                       np.array([0, 1])])
    np.testing.assert_allclose(precision, [1.0, 0.0, 0.5])
    np.testing.assert_allclose(hit, [1.0, 0.0, 1.0])


def attention_on_feature_zero(model):
    """Attention logit 20 * 0.5 * tanh(relu(x_0)): high on tiles with a positive feature 0."""
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.project[0].weight[0, 0] = 1.0
        model.attention.a[0].weight[0, 0] = 1.0
        model.attention.c.weight[0, 0] = 20.0
    return model


@pytest.fixture(scope='module')
def cohort(tmp_path_factory):
    """Eight slides stored as images, two folds; three annotated test slides."""
    root = tmp_path_factory.mktemp('cohort')
    rng = np.random.default_rng(0)
    for d in ('features', 'images', 'splits', 'annotations'):
        (root / d).mkdir()
    coords = grid_coords(SIZE, SIDE)
    annotated = {
        'slide00': ('macro', [('Tumor', square(96, 96, 224, 224)),
                              ('Exclusion', square(160, 160, 192, 192))]),
        'slide01': ('micro', [('_0', square(400, 32, 470, 100))]),
        'slide04': ('itc', [('Tumor', square(260, 260, 280, 280))]),
    }
    rows = []
    for i in range(8):
        sid = f'slide{i:02d}'
        stage, polygons = annotated.get(sid, ('negative', None))
        inside = np.zeros(len(coords), dtype=bool)
        if polygons:
            path = write_asap(root / 'annotations' / f'{sid}.xml', polygons)
            inside, _ = localisation.label_tiles(coords, SIDE, path)
        feats = rng.normal(size=(len(coords), DIM)).astype(np.float32)
        feats[:, 0] = np.where(inside, 5.0, -5.0)
        with h5py.File(root / 'features' / f'{sid}.h5', 'w') as f:
            f['features'] = feats
            f['coords'] = coords
            f['coords'].attrs['level_dim'] = np.array([SIZE, SIZE])
            f['coords'].attrs['patch_size_level0'] = SIDE
        img = rng.integers(120, 255, size=(SIZE, SIZE, 3), dtype=np.uint8)
        Image.fromarray(img).save(root / 'images' / f'{sid}.png')
        rows.append({'slide_id': sid, 'label': int(stage != 'negative'), 'case_id': f'case{i:02d}',
                     'stage': stage})
    pd.DataFrame(rows).to_csv(root / 'labels.csv', index=False)
    ids = [r['slide_id'] for r in rows]
    for fold in range(2):
        test = ids[fold * 4: fold * 4 + 4]
        train = [s for s in ids if s not in test]
        with open(root / 'splits' / f'splits_{fold}.csv', 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['train', 'val', 'test'])
            for j in range(len(train)):
                w.writerow([train[j], '', test[j]])
    (root / 'cohort.yaml').write_text(
        'name: synthetic\nclasses: [negative, metastasis]\nlabels: labels.csv\nsplits: splits\n'
        f'folds: 2\nfeatures:\n  path: features/{{slide_id}}.h5\n  dim: {DIM}\n'
        'slides:\n  image: images/{slide_id}.png\n')

    out = root / 'outputs' / 'synthetic'
    for name, settings in (('ixtli_seed0', {'model': 'ixtli', 'pool': 'attention',
                                            'unet_arch': 'simple', 'thumbnail_size': 64,
                                            'grid_size': 32, 'sample_temperature': 1.0}),
                           ('abmil', {'model': 'clam_sb', 'dropout': 0.0})):
        (out / name / 'checkpoints').mkdir(parents=True)
        (out / name / 'run.yaml').write_text(yaml.safe_dump(settings))
    torch.manual_seed(0)
    for fold in range(2):
        ckpt = out / 'ixtli_seed0' / 'checkpoints'
        torch.save(build_unet('simple', out_size=32, pretrained=False).state_dict(),
                   ckpt / f'unet_fold_{fold}.pt')
        torch.save(AttentionMIL(DIM, 2).state_dict(), ckpt / f'head_fold_{fold}.pt')
        torch.save(attention_on_feature_zero(CLAMSB(DIM, 2, dropout=0.0)).state_dict(),
                   out / 'abmil' / 'checkpoints' / f'clam_fold_{fold}.pt')
    return root


def test_localisation_cli(cohort, capsys):
    common = ['--cohort', str(cohort / 'cohort.yaml'), '--output-root', str(cohort / 'outputs'),
              '--annotations', str(cohort / 'annotations'), '--selector', 'ixtli_seed0',
              '--device', 'cpu', '--folds', '0-1', '--budgets', '4,16,300', '--draws', '3']
    localisation.main(common + ['--attention', 'abmil'])
    out = cohort / 'outputs' / 'synthetic' / 'ixtli_seed0' / 'localisation'
    slides = pd.concat([pd.read_csv(out / f'fold_{f}_slides.csv') for f in (0, 1)])
    assert set(slides.slide_id) == {'slide00', 'slide01', 'slide04'}
    assert set(slides.strategy) == set(localisation.STRATEGIES)
    assert len(slides) == 3 * len(localisation.STRATEGIES) * 3
    assert slides.precision.between(0, 1).all() and slides.hit.between(0, 1).all()

    s0 = slides[slides.slide_id == 'slide00']
    assert (s0.lesion_tiles == 15).all() and np.allclose(s0.chance, 15 / 256)
    assert np.allclose(s0.lesion_area, (128 ** 2 - 32 ** 2) / SIZE ** 2, atol=1e-3)
    s4 = slides[slides.slide_id == 'slide04']
    assert (s4.lesion_tiles == 1).all(), 'the centre (272, 272) of one tile'

    oracle = slides[(slides.strategy == 'attention_topk') & (slides.k == 4)]
    assert np.allclose(oracle.precision, np.minimum(oracle.lesion_tiles, 4) / 4)
    assert (oracle.hit == 1).all()
    stochastic = slides[(slides.strategy == 'random') & (slides.k == 4)]
    assert (stochastic.draws == 3).all()
    every = slides[slides.k == 300]
    assert (every.draws == 1).all()
    assert np.allclose(every.precision, every.chance)
    assert np.allclose(every.hit, (every.lesion_tiles > 0).astype(float))

    summary = pd.read_csv(out / 'summary.csv')
    assert list(dict.fromkeys(summary.stage)) == ['itc', 'micro', 'macro', 'all']
    overall = summary[(summary.stage == 'all') & (summary.strategy == 'attention_topk')
                      & (summary.k == 4)]
    assert int(overall.slides.iloc[0]) == 3
    assert 'attention_topk' in capsys.readouterr().out

    # A second call reuses the slide tables; the draws of a strategy do not depend on the
    # other strategies evaluated.
    before = os.path.getmtime(out / 'fold_0_slides.csv')
    localisation.main(common + ['--attention', 'abmil'])
    assert os.path.getmtime(out / 'fold_0_slides.csv') == before
    other = cohort / 'random_only'
    localisation.main(common + ['--attention', 'abmil', '--strategies', 'random', '--out', str(other)])
    alone = pd.read_csv(other / 'fold_0_slides.csv')
    joint = pd.read_csv(out / 'fold_0_slides.csv')
    joint = joint[joint.strategy == 'random'].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, joint)

    # A directory holds the results of one set of settings.
    with pytest.raises(SystemExit, match='other settings'):
        localisation.main(common + ['--rule', 'centre'])

    # Without --attention, the attention strategies use the selector run's own head.
    own = cohort / 'own_head'
    localisation.main(common + ['--strategies', 'attention_sample,selector_sample',
                                '--out', str(own)])
    assert set(pd.read_csv(own / 'summary.csv').strategy) == {'attention_sample', 'selector_sample'}
