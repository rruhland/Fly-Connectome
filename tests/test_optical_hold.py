import gzip
import json

import numpy as np
import pytest
from scripts.continual import optical_hold_score as study


def test_delivery_and_signed_interpolation():
    stream = study.series([[t, t+.01, [0., 20.-30.*t, 76.]] for t in (-.1, 0., .1, .2)])
    stale, available = study.delta(stream, 0, None)
    assert stale == 3. and available == .01
    after, ready = study.delta(stream, 0, .05)
    assert after == pytest.approx(3.) and ready == pytest.approx(.21)
    assert study.delta(stream, 1, .09) is None
    with pytest.raises(ValueError):
        study.series([[0., -.01, [1., 2., 3.]], [.1, .2, [1., 2., 3.]]])


def test_no_future_marks_used_for_scale_or_slope():
    rows = [[i/30, (i+1)/30, [0., i*i*.02, 76.]] for i in range(-20, 21)]
    altered = [[s, t, [0., y if t <= 0 else -y, 76. if t <= 0 else 152.]]
               for s, t, (_, y, _) in rows]
    baseline = np.zeros(31)
    a, x, n = study.estimates(rows, rows, baseline, .04)
    b, y, m = study.estimates(altered, altered, baseline, .04)
    assert n == m and n > 0 and x == y and a[0] == b[0]
    assert a[-1]['side'] == pytest.approx(-b[-1]['side'])


def test_archive_and_reproduction():
    report = study.report()
    rows = report.pop('rows')
    assert rows == json.loads(gzip.decompress((study.ROOT/'windows.json.gz').read_bytes()))
    assert report == json.loads((study.ROOT/'results.json').read_text())
    assert report['check']['side_stamps'] == report['check']['wrist_matched'] == 104
    group = report['groups']['assigned']['carry']
    assert group['pitch']['n'] == 25 and group['pitch']['positive'] == 12
    assert group['pitch']['side']['hit'] == 10
    assert group['post']['side']['mae'] < group['post']['both']['mae'] < group['post']['nominal']['mae']
    assert all(r['delay_ms'] >= 0 for r in rows)
    for blade in (0, 1):
        a, b = [report['groups'][f'{blade}{m}']['carry']['post'] for m in (0, 1)]
        assert a['side'] == b['side'] and a['nominal'] == b['nominal']
