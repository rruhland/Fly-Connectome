import numpy as np
import pytest

from scripts.continual.chroma_speed import travel


def test_orange_integration_and_center():
    img = np.zeros((120, 90, 3), np.uint8)
    color = [15, 126, 248]
    x, y = np.meshgrid(np.arange(90), np.arange(120))
    img[(x-45)**2+(y-60)**2 <= 10**2] = color
    assert travel(img, (45., 60.), 10.) == pytest.approx(0., abs=1.e-6)
    marks = [np.roll(img, d, axis=0) for d in range(-15, 16)]
    spread = np.mean(marks, axis=0).astype(np.uint8)
    assert 2.4 < travel(spread, (45., 60.), 10.) < 3.3


def test_no_invented_measurement():
    img = np.full((100, 100, 3), [17, 21, 185], np.uint8)
    assert travel(img, None, 20.) is None
    assert travel(img, (50., 50.), None) is None
    assert travel(img, (50., 50.), 20.) is None
    with pytest.raises(ValueError):
        travel(img, (50., 50.), 0.)


def test_readout_and_radius_normalization():
    from scripts.continual import chroma_speed_score as s
    marks = [s.size.view.lens.Mark(i*32-10, i*32, gap, .1)
             for i, gap in enumerate([12, 11, 10, 6, 2, 4, 5, 3, 2, 3], -2)]
    sizes = [1., 1., 1., 1.5, 1.3, 1.1, 1., 1., 1., 1.]
    e = s.size.evidence(marks, sizes)
    lengths = [None, None, 1., 3., .5, 1.5, 1000., 0., 0., 0.]
    add = s.add(marks, e, sizes, lengths)
    assert add == s.add(marks[:6], e, sizes[:6], lengths[:6])
    assert add['color'][-4:] == [3., .5, 1.5, .5]
    assert add['raw'] == e['size']
    assert list(s.signature(e, 'size')) == [6., 2., 4., 15., 13., 11.]
    lengths[5] = None
    assert s.add(marks, e, sizes, lengths) is None


def test_prior_and_wrong_sign_control():
    from scripts.continual import chroma_speed_score as s
    e = dict(position=[1.], size=[1.], raw=[1.], color=[1.], ballistic=200.)
    rows = [dict(evidence=e, target=190.), dict(evidence=e, target=100.)]
    s.forecast(rows, {k: [210.] for k in s.KEYS})
    assert rows[0]['predictions']['color'] == rows[0]['predictions']['color_update']
    assert rows[1]['predictions']['color_update'] == 200.
    assert rows[1]['predictions']['color_wrong'] == 220.


def test_paired_shutter_results():
    from scripts.continual import chroma_speed_score as s
    result = s.read(s.ROOT/'results.json.gz')
    assert sum(r['reads'] for r in result['receipts'].values()) == 10500
    eligible = []
    for name, groups in result['history'].items():
        report = s.reduce(groups)
        assert all(value == result['stats'][name][key] for key, value in report.items())
        eligible.extend(r for group in groups for r in group if s.size.usable(r))
    assert len(eligible) == 38
    assert all(max(r['evidence']['raw'][-4:-1]) < 1. for r in eligible)
    assert sum(r['evidence']['color'][-2] == 0. for r in eligible) == 18


def test_matched_camera_history():
    import json
    from scripts.continual import chroma_speed_score as s
    d = json.loads((s.ROOT/'reconstruction.json').read_bytes())
    for row in d['rows']:
        for name in ('fast', 'short', 'moved', 'rigid'):
            assert max(row['sizes'][name]) < 1.
        assert min(row['sizes']['recorded']) > 1.
        assert min(row['sizes']['corrected']) > 1.
