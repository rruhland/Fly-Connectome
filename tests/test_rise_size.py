import gzip
import json

import pytest

from scripts.continual import rise_size as s


def frames():
    return [s.view.lens.Mark(i*32-10, i*32, gap, .1)
            for i, gap in enumerate([12, 11, 10, 6, 2, 4, 5, 3, 2, 3], -2)]


def test_readout_never_uses_later_size_or_label():
    m = frames()
    r = [1., 1., 1., 1.5, 1.3, 1.1, 1., 1., 1., 1.]
    e = s.evidence(m, r)
    assert e['size'][:-4] == e['position']
    assert e['size'][-1] == pytest.approx(.2)
    assert e['at'] == 96
    assert s.evidence(m[:5], r[:5]) is None
    assert s.evidence(m[:6], r[:6]) == e
    assert s.evidence(m, r[:6]+[None]*4) == e
    assert s.evidence(m, r[:5]+[None]*5) is None
    sample = s.example(1, m, r, desk=True)
    assert sample['target'] == 128
    assert sample['lead']['40'] == 46


def test_forecast_before_update_and_reset():
    e = dict(position=[1], size=[1], ballistic=100.)
    g = [dict(evidence=e, target=200.), dict(evidence=e), dict(evidence=e, target=120.)]
    w = dict(position=[220.], size=[240.])
    s.replay(g, w)
    assert [r['n'] for r in g] == [0, 1, 1]
    assert [r['predictions']['size_update'] for r in g] == [240., 220., 220.]
    assert g[2]['predictions']['size_wrong'] == 260.
    assert g[2]['predictions']['cold'] == 225.
    s.replay(g[2:], w)
    assert g[2]['n'] == 0 and g[2]['predictions']['size_update'] == 240.


def test_future_stamp_rejected():
    m = frames()
    m[4] = s.view.lens.Mark(65., 64., 2., .1)
    with pytest.raises(ValueError):
        s.evidence(m, [1.]*len(m))


def test_archived_comparisons():
    saved = json.loads(gzip.decompress((s.ROOT/'results.json.gz').read_bytes()))
    for name, groups in saved['rows'].items():
        assert s.stats(groups, measured=name == 'desk') == saved['stats'][name]
    assert saved['stats']['desk']['lead']['40']['by100'] == 5
    assert saved['stats']['even']['contrasts']['size_vs_position']['gain'] < 0
