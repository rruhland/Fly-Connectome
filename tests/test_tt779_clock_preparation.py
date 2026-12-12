from pathlib import Path
import numpy as np
from scripts.experimental import tt779_rescue_phase as A, tt780_onset_transfer as D
from scripts.experimental import tt781_induced_flights as V, tt782_optical_displacement as W
from scripts.experimental import tt785_contextual_skills as K
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_matched_lessons_and_fair_cohorts():
    for m in (A,D,V,W,K):
        assert _hash(m.PLAN)==_read(m.ROOT/'summary.json')['protocol']
        assert all(_hash(Path(f))==v for f,v in _read(m.PLAN)['pins'].items())
    s = _read(A.ROOT/'summary.json')
    assert len(s['rows'])==14 and len({r['game'] for r in s['rows']})==14
    assert s['stats']['joint'] and s['stats']['partial']
    x = _read(D.ROOT/'summary.json')
    y = _read(V.ROOT/'summary.json')
    assert len(x['rows'])==213
    for r,b in zip(x['rows'],y['rows'],strict=True):
        assert r['grades'][0]==b['grades'][0]
        assert 0<=r['gain']<=1
        if r['panel']=='carry':
            assert r['seen']==sum(v['won'] and v['game']<r['game'] for v in s['rows'])
        else:
            assert r['seen']==13
    assert not x['advance'] and not y['advance'] and not y['forecast']


def test_optical_slope_is_linear_around_the_original_query():
    p = A.T.Policy()
    x = np.array([.15,-.9,.98,-.4,-3.8,.7])
    v = np.array([.01,.015,-.02])
    d = W.slope(p,8,x,v)
    assert d.shape==(20,5) and np.linalg.norm(d)>0.
    np.testing.assert_allclose(-d,W.slope(p,8,x,-v),atol=1.e-12)
    np.testing.assert_allclose(0.,W.slope(p,8,x,np.zeros(3)),atol=1.e-12)


def test_contextual_update_normalizes_each_group_and_bounds_divergence():
    r = np.array([[1.,1.,1.,1.,1.],[0.,0.,1.,0.,0.]])
    p = K.tilt(r,K.PRIOR)
    np.testing.assert_allclose(p[0],K.PRIOR)
    np.testing.assert_allclose(p.sum(1),np.ones(2))
    assert np.argmax(p[1])==2
    kl = np.mean((p*np.log(p/K.PRIOR)).sum(1))
    assert .0999<kl<=.1
    np.testing.assert_allclose(p,K.tilt(r+np.array([[1.2],[-.4]]),K.PRIOR))
