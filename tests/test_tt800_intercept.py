import numpy as np
from scripts.experimental import tt800_action_matrix as B, tt801_flight_classes as F
from scripts.experimental import tt802_encoder_credit as T, tt803_intercept_response as R
from scripts.experimental import tt804_attempt_memory as K
from scripts.experimental.tt4_transfer_trial import _read,_hash


def study(module):
    s = _read(module.ROOT/'summary.json')
    assert s['protocol']==_hash(module.PLAN)
    assert all(_hash(B.Path(k))==h for k,h in _read(module.PLAN)['pins'].items())
    return s


def test_teacher_options_are_from_earlier_distinct_games():
    s = study(B)
    assert len(set(s['lessons']))==13
    assert s['choice'] is None and B.stats(s['rows'])==s['pooled']
    assert all(r['panel']!='TT775' for r in s['rows'])
    assert s['pooled']['matched']==18 and s['pooled']['faults']==23


def test_camera_class_censors_unobserved_and_preserves_paid():
    assert F.label(False,[]) is None and F.label(True,[])==0
    assert F.label(False,[(18,[0,-1.,1.,0,4.,-3.])])==1
    assert F.label(False,[(24,[0,-.8,1.,0,4.,1.])])==2
    assert F.label(False,[(24,[0,-.8,1.,0,4.,4.])])==3
    m = F.Classes()
    x = m.mu[0].copy()
    p = m.predict(x)
    m.update(x,None)
    np.testing.assert_array_equal(p,m.predict(x))
    m.update(x,0)
    assert m.predict(x)[0]>p[0]


def test_recomputed_decisions_and_encoder_credit():
    for mod in (F,T):
        s = study(mod)
        f = mod.ROOT/'rows.json.gz'
        assert _hash(f)==s['rows']
        rows = _read(f)
        assert len(rows)==2571 and not s['advance']
        assert mod.stats([r for r in rows if r['panel']!='TT775'])==s['held']
    assert T.observed(None,None,[None]*20) is None
    m = T.Credit()
    u = np.ones(2)
    np.testing.assert_array_equal(m.predict(u),np.zeros(3))
    m.update(u,np.array([2,4,-7]),False)
    assert m.predict(u)[2]<0<m.predict(u)[0]


def test_intercept_inward_and_forward_time_shift():
    z = np.zeros(22)
    z[1:4] = [.08,.023,0]
    z[5:8] = [0,1,0]
    z[14:17] = [1,-4,0]
    z[17] = 4
    pose = np.eye(6)[:,:2]
    rate = np.zeros_like(pose)
    radial,dv,lag = R.effect(z,pose,rate)
    np.testing.assert_allclose(radial,[-1,-.25])
    np.testing.assert_allclose(lag,[0,-.25])
    np.testing.assert_allclose(dv[:,0],0)
    rate[1,0] = 1
    assert R.effect(z,pose,rate)[1][1,0]==1.84


def test_only_chosen_award_can_affect_next_action():
    s = study(R)
    assert R.stats(s['rows'])==s['pooled'] and s['choice'] is None
    q = study(K)
    features = {K.index(r):r['x'] for r in _read(F.ROOT/'rows.json.gz')}
    assert list(K.replay(s['rows'],features))==q['rows']
    assert q['fixed'] and not q['carry']
    x = K.key(70.,2.,-.15)
    assert x==K.key(70.,2.,.15)
    m = K.Memory()
    assert not m.predict(x)
    m.update(x,False,False)
    assert m.predict(x)
    m.update(x,True,False)
    assert not m.predict(x)


def test_matched_native_agreement_and_signs():
    from scripts.experimental import tt805_native_intercept as N
    s = study(N)
    trials = []
    for k,h in s['files'].items():
        assert _hash(N.ROOT/k)==h
        z = _read(N.ROOT/k)
        assert z['protocol']==s['protocol']
        p = _read(N.Path(z['source']['file']))['points'][z['source']['point']]
        for r in z['rows']:
            assert p['credit'][r['leg']]['legal']==r['results'][0]['legal']
            assert p['opening_count']+r['leg']<30 and r['radius']>=.07
            assert K.physical(r['depth'],r['width'])
            trials.append(r)
    assert s['advance'] and len(trials)==34
    assert N.W.stats(trials,False)['legal']==[16,21,4]
