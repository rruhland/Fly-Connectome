import numpy as np
from scripts.experimental import tt1672_delay_transfer as D
from scripts.experimental.tt4_transfer_trial import _read

E, N = D.E, D.E.N


def test_new_strokes_and_roll_commands():
    cases = _read(N.PLAN)['cases']
    earlier = _read(N.R.PLAN)['cases']
    assert len({v['shot']['id'] for v in cases})==12
    assert not {v['shot']['vel_y'] for v in cases}.intersection(v['shot']['vel_y'] for v in earlier)
    result = N.analyze()
    assert result==_read(N.ROOT/'summary.json') and result['passed']
    assert all(g['clean']==12 for g in result['groups'].values())


def test_first_sight_clock_ignores_future():
    z = _read(N.ROOT/'0-release.json.gz')
    prefix = E.prefix(z)
    plan = _read(E.PLAN)
    fit = plan['fit']
    pred = E.forecast(*prefix,fit)
    z['optics'][z['cue']-13:] = []
    z['history'][z['cue']+1:] = []
    assert E.forecast(*E.prefix(z),fit)==pred
    result = E.analyze()
    assert result==_read(E.ROOT/'summary.json') and result['passed']
    assert fit['samples']==202
    assert all(r['lead_ms']>120 for r in result['rows'])


def test_delay_transfer_and_frozen_first_flights():
    result = D.analyze()
    assert result==_read(D.ROOT/'summary.json')
    delays = D.delays()
    for r in result['rows']:
        np.testing.assert_allclose(r['correction']['delay']-r['original']['delay'],delays['delta'])
        assert r['direct']['delay']==delays['new']
        assert all(r[k]['rise_mm'] is not None for k in D.ARMS)


def test_projection_diagnostic_uses_same_clock_trials():
    from scripts.experimental import tt1673_clock_inputs as X
    result = X.analyze()
    assert result==_read(X.ROOT/'summary.json')
    assert result['mean_ms']['stereo']==_read(E.ROOT/'summary.json')['time_ms']
