import json
import gzip
import numpy as np
import pytest

from scripts.continual import release_leverage as span, motion_delay as lag
from scripts.continual import group_response as fit, group_play as play


def first():
    return json.loads(span.laws.start.DATA.read_text())['rows'][0]


def test_location_is_external_and_delay_does_not_preempt_activation():
    r = first()
    p = np.array(r['params'])
    shifted = span.shift(p,-30)
    assert np.flatnonzero(shifted!=p).tolist()==[116]
    assert p[116]-shifted[116]==pytest.approx(.03)
    x = span.commands(r)
    assert np.all(x[:,:r['lock']]==p[110:115])
    for d in (1,2):
        np.testing.assert_array_equal(x[d,d:,1:4],x[0,:-d,1:4])
        np.testing.assert_array_equal(x[d,:,[0,4]],x[0,:,[0,4]])


def test_timing_changes_only_early_response():
    p = np.array(first()['params'])
    np.testing.assert_array_equal(lag.changed(p,0),p)
    for d in (-.85,.85):
        k = lag.changed(p,d)
        np.testing.assert_array_equal(k[:31],p[:31])
        np.testing.assert_array_equal(k[58:],p[58:])
        for j in (31,40,49):
            assert k[j+8]==p[j+8]
        assert np.all(d*(lag.response(k)-lag.response(p))<0)


def test_population_changes_only_bias_and_ignores_permutation():
    v = np.arange(54.)
    a = np.array([.78,.22,.38])
    np.testing.assert_allclose(fit.effective(v,a),v[:44],atol=1e-11)
    h = fit.effective(v,a+.2)
    np.testing.assert_allclose(h[:10],v[:10]+v[44:])
    np.testing.assert_allclose(h,fit.effective(v,a[::-1]+.2))
    np.testing.assert_array_equal(h[10:],v[10:44])
    np.testing.assert_array_equal(fit.effective(v[:44],a+.2),v[:44])
    assert v[0]==0


def test_common_exposure_and_protected_holds():
    d = json.loads(fit.MODEL.read_text())
    assert d['models']['joint']['initial']==d['models']['group']['initial']
    assert d['models']['joint']['w'][44:]==[0.]*10
    assert play.policy()==json.loads(play.MODEL.read_text())
    for g in range(4):
        with gzip.open(play.ROOT/'online'/f'part-{g}.json.gz') as f:
            rows = json.load(f)
        assert len(rows)==9 and set(d['training']).isdisjoint(r['seed'] for r in rows)
        assert not any(t['started'] for t in rows[-1]['trace'])
        assert all(r['level']==play.level(g,j) for j,r in enumerate(rows))
        assert all('lag' not in t['obs'] and 'level' not in t['obs'] for r in rows for t in r['trace'])


def test_intervention_preserves_actual_prefix_and_removes_future_requests():
    from scripts.continual import active_span
    r = first()
    original = np.array(r['commands'][0])
    tapes = active_span.prefixes(r)
    np.testing.assert_array_equal(tapes[-1],original)
    for j,u in enumerate(tapes):
        stop = r['lock']+j
        np.testing.assert_array_equal(u[:stop],original[:stop])
        assert (u[stop:]==original[stop-1]).all()
