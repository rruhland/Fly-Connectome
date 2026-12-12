from pathlib import Path

import numpy as np

from scripts.experimental import tt1732_history_choice as C
from scripts.experimental.tt4_transfer_trial import _hash, _read

W, H = C.W, C.H


def test_bounce_and_causal_packets():
    # With delayed optical samples the last estimate before a bounce can be low.
    x = [.1, -.9, .77, -.55, -4., -2.7]
    assert H.flight(x, False)[1] < .68 < H.flight(x)[1]
    x[-1] *= -1
    np.testing.assert_array_equal(H.flight(x, False), H.flight(x))
    _, pt, k = next(H.later())
    ticks = pt['windows'][k]['ticks']
    arm = H.R.Arm()
    for end in (4, 6):
        original = H.features(ticks, arm, end)
        changed = H.features(ticks[:end+1]+[None], arm, end)
        for key, value in original.items():
            np.testing.assert_array_equal(value, changed[key])


def test_disjoint_forecasts_and_credit():
    p, s = _read(H.PLAN), _read(H.ROOT/'summary.json')
    assert s['protocol'] == _hash(H.PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    held = H.collect(H.later())
    test = sum(held.values(), [])
    before = sum(H.collect(H.historical()).values(), [])
    train = H.disjoint(before, test)
    assert len(train) == s['train'] == 165
    for key in ('launch', 'release'):
        assert {r[key] for r in train}.isdisjoint(r[key] for r in test)
    rows = []
    for name, cases in held.items():
        data = H.evaluate(train, cases)
        assert data == s['results'][name]
        rows.extend(data['rows'])
        np.testing.assert_allclose(data['rows'][0]['scores'][0], H.A.predict(train, cases[0]))
        if name == '1605':
            modified = cases[:5]+[dict(r, fault=1-r['fault']) for r in cases[5:]]
            changed = H.evaluate(train, modified)['rows']
            assert [r['scores'] for r in changed[:6]] == [r['scores'] for r in data['rows'][:6]]
    assert s['pooled'] == H.stats(rows) and s['auc_gain_interval'] == H.uncertainty(rows)
    assert H.passed(s['pooled']) and s['passed']


def test_matched_options_and_selection():
    assert W.report() == _read(W.ROOT/'summary.json')
    s = C.report()
    assert s == _read(C.ROOT/'summary.json')
    assert s['results']['later']['history']['stats']['legal'][:4] == [17, 18, 17, 18]
    assert s['results']['replication']['history']['stats']['legal'][:4] == [28, 26, 28, 26]
