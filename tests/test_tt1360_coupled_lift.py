from pathlib import Path

import numpy as np

from scripts.experimental import tt1360_coupled_lift as T, tt1361_lift_audit as A
from scripts.experimental import tt1362_lift_prediction as F
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_signed_readout_and_windows():
    plan = _read(T.PLAN)
    assert plan['targets'] == T.TARGETS.tolist()
    assert all(_hash(Path(k)) == h for k, h in plan['pins'].items())
    summary = _read(A.SRC)
    assert summary['protocol'] == _hash(T.PLAN)
    with np.load('artifacts/tt1005_stroke_observations/approaches.npz') as f:
        lift = T.Lift((f['stride'],), f['gain'])
    inputs = [r for source in (T.P, T.L) for r in _read(source.ROOT/'summary.json')['rows']]
    for r, z in zip(inputs, summary['records'], strict=True):
        assert r['source'] == z['source'] and z['legal'][0] == r['paid']
        pt = _read(Path(r['f']))['points'][r['j']]
        w = pt['windows'][r['k']]
        tick = w['ticks'][8]
        assert z['active'] == T.eligible(w['ticks'][0]['x'], tick['x'])
        event = next((e for e in pt['events'] if e['step'] >= w['t'] and
                      e['kind'] == 'separation' and e.get('collider') == 'learner_racket'), None)
        if event:
            np.testing.assert_allclose(z['events'][0]['exit'], event['velocity'], atol=1e-8, rtol=0.)
        else:
            assert z['events'][0]['exit'] is None
        if not z['active']:
            assert len(set(z['legal'])) == 1
            continue
        h, change = lift.read(tick['x'], np.array(tick['q']))
        assert h == z['h'] and 3 <= h <= 8
        assert not change[0].any() and abs(change).max() < .55000001
        np.testing.assert_allclose(change[1], -change[2], atol=1e-10)
        for target, row in zip(T.TARGETS, change, strict=True):
            single = lift.read(tick['x'], np.array(tick['q']), target[None])[1][0]
            np.testing.assert_allclose(single, row, atol=1e-10)


def test_separate_launch_scores():
    s = _read(A.SRC)
    seen = set()
    for label in ('development', 'retention', 'left'):
        rows = [r for r in s['records'] if r['group'] == label]
        launches = {r['launch'] for r in rows}
        assert launches.isdisjoint(seen)
        seen.update(launches)
        assert s['stats'][label] == T.stats(rows)
    assert [s['stats'][k]['legal'][:3] for k in ('development', 'retention', 'left')] == [
        [17, 15, 17], [7, 7, 5], [0, 0, 1]]
    assert sum(v['signed'] for v in s['stats'].values()) == 27


def test_effect_accounting_and_model_comparison():
    audit = _read(A.ROOT/'summary.json')
    assert audit['script'] == _hash(Path(A.__file__)) and audit['source'] == _hash(A.SRC)
    prediction = _read(F.ROOT/'summary.json')
    assert all(_hash(Path(k)) == h for k, h in prediction['pins'].items())
    rows = _read(A.SRC)['records']
    assert len(audit['records']) == 21
    for r, p in zip(audit['records'], prediction['records'], strict=True):
        assert r['index'] == p['index']
        sample = rows[r['index']]
        assert sample['group'] == 'development'
        base, edit = sample['events'][:2]
        for j, key in enumerate(('up', 'tilt')):
            np.testing.assert_allclose(sum(r[key]), edit[key]-base[key], atol=1e-8)
            np.testing.assert_allclose(sum(r[key]), p['actual'][j], atol=1e-8)
    actual = np.array([r['actual'] for r in prediction['records']])
    for label in ('linear', 'local', 'zero'):
        est = np.array([r[label] for r in prediction['records']]) if label != 'zero' else 0.
        rms = np.sqrt(np.mean((actual-est)**2, axis=0))
        np.testing.assert_allclose(rms, prediction['stats'][label]['rms'])
