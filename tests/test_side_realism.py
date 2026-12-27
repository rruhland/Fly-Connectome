import json

import numpy as np
import pytest

from scripts.continual import side_realism as study, side_realism_score as score


def test_registered_partition_and_color():
    assert study.digest(study.PLAN) == study.LOCK
    assert len(study.CASES) == 14 and len(study.CALIBRATION) == 12
    assert not set(study.CASES).intersection(study.CALIBRATION)
    assert set(study.LOSSES).issubset(study.CASES)
    colors = []
    for i in study.CALIBRATION:
        path = study.ROOT.parent / 'cl1792_side_mix' / f'replay-{i}.json'
        colors.append(json.loads(path.read_bytes())['records'][0]['color'])
    assert np.median(colors, axis=0).tolist() == [12.5, 113., 222.]


def test_constant_light_round_trip_and_noncommuting_motion():
    np.testing.assert_allclose(study.encode(study.LINEAR), np.arange(256), atol=.0001)
    assert 185 < study.encode(.5*(study.LINEAR[0]+study.LINEAR[255])) < 187
    assert (study.encode(study.LINEAR[0])+study.encode(study.LINEAR[255]))/2 == pytest.approx(127.5)


def test_projected_shading_does_not_darken_background():
    pytest.importorskip('cv2')
    phi = np.arange(64)*np.pi/32
    rim = np.c_[12+8*np.cos(phi), 12+8*np.sin(phi)]
    delta = np.zeros((25, 25, 3), np.float32)
    study.shade_delta(delta, np.ones_like(delta), rim)
    assert np.all(delta[0] == 0)
    assert np.all(delta <= 0) and np.min(delta) >= -.551
    assert delta[9, 9, 0] > delta[15, 15, 0]
    prior = delta.copy()
    study.shade_delta(delta, np.ones_like(delta), rim + 100.)
    np.testing.assert_array_equal(delta, prior)


def test_substitute_and_withheld_marks_cannot_seed_the_reader():
    cv2 = pytest.importorskip('cv2')
    reader = study.History([12.5, 113., 222.])
    image = np.full((146, 164, 3), 140, np.uint8)
    cv2.circle(image, (82, 35), 21, (14, 110, 217), -1)
    assert reader.read(0., image, genuine=False, removed=False)['raw']
    assert reader.track.last is None and not reader.readers['local'].history
    assert reader.read(0., image, genuine=True, removed=True)['raw']
    assert reader.track.last is not None and not reader.readers['local'].history
    for i in range(1, 6):
        reader.read(.032*i, image, genuine=True, removed=False)
    local, fixed = [reader.readers[k] for k in study.ROLES]
    assert local.setup[0].tolist() == [14, 110, 217]
    assert fixed.setup[0].tolist() == [12.5, 113., 222.]
    prior = reader.track.last
    reader.read(.192, image, genuine=False, removed=False)
    assert reader.track.last == prior
    assert len(local.history) == len(fixed.history) == 5


def test_only_blank_nonwithheld_alternatives_reach_fallback():
    proposal = dict(area=1., radius=20., mark=dict(center=[30., 55.], area=1.))
    evidence = {k: dict(raw=None, local=proposal) for k in ('genuine', 'left', 'right')}
    evidence['right']['raw'] = [30., 55., 20.]
    current = dict(cameras=dict(original=evidence), truth=[30., 55.], removed=False)
    row = score.evaluate(178405, 1, current, 'original', 'local')
    assert row['hits'] == ['left', 'right'] and row['fallback'] == ['left']
    row = score.evaluate(178405, 0, dict(current, removed=True), 'original', 'local')
    assert not row['fallback'] and not row['eligible']


def test_reconstruct_saved_results_and_references():
    data = json.loads((study.ROOT/'results.json').read_bytes())
    assert all(study.digest(p) == sig for p, sig in data['pins'].items())
    trial = {}
    for i in study.CASES:
        trial[i] = json.loads((study.ROOT/f'trial-{i}.json').read_bytes())
        assert all(study.digest(p) == sig for p, sig in trial[i]['pins'].items())
        reference = study.ROOT.parent / 'cl1792_side_mix' / f'replay-{i}.json'
        old = json.loads(reference.read_bytes())
        for rec, orig in zip(trial[i]['records'], old['records'], strict=True):
            for k, item in rec['cameras']['original'].items():
                assert item['hash'] == orig['evidence'][k]['hash']
                assert item['local']['mark'] == orig['evidence'][k]['answers']['learn']['mark']
                assert item['local']['forecast'] == orig['forecast']
    for camera in study.SCENES:
        for role in study.ROLES:
            rows = [score.evaluate(t['seed'], j, x, camera, role)
                    for t in trial.values() for j, x in enumerate(t['records'])]
            assert score.report(rows) == data['reports'][camera][role]
    local = [data['reports'][camera]['local'] for camera in study.SCENES]
    assert [r['primary']['correct'] for r in local] == [6, 0, 1]
    assert local[0]['passive'] and not data['robust']


def test_signed_radius_plot_matches_trial_files():
    import xml.etree.ElementTree as et
    from scripts.continual import side_realism_plot as plot
    svg = (study.ROOT/'radius.svg').read_text()
    assert plot.draw() == svg
    assert et.fromstring(svg).tag.endswith('svg')
