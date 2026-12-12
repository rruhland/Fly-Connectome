from pathlib import Path
import numpy as np

from scripts.experimental import tt758_wide_response as W, tt759_wide_transfer as X
from scripts.experimental import tt762_visual_consequence as K
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_wide_trigger_has_speed_and_direction_limits():
    assert W.flagged([.25,-1.13,1.,.7,-4.,0.])
    assert W.flagged([-.25,-1.13,1.,-.7,-4.,0.])
    assert not W.flagged([.25,-1.13,1.,-.7,-4.,0.])
    assert not W.flagged([.34,-1.,1.,0.,-2.6,0.])
    assert not W.flagged([.34,-1.6,1.,0.,-4.,0.])
    assert W.response(None,5,None,np.array([.08,0.,0.]),3.3)==('hold',None)


def test_signed_response_and_bounds_on_native_input():
    m = W.P.Motor()
    kinds = set()
    for c in sum(_read(W.PLAN)['jobs'],[]):
        point = _read(Path(c['file']))['points'][c['point']]
        for k in c['legs']:
            d,e,u,r = W.decode(m,point['windows'][k])
            assert e==point['credit'][k]['eligibility']
            assert u.shape==d.shape==(10,5) and 0.<abs(u).max()<=.40000001
            assert (r['role']=='reach')==(np.linalg.norm(r['off'])>.08)
            kinds.add(r['role'])
    assert kinds=={'reach','brake'}


def test_matched_transfer_controls_reissued():
    for study,n,paid in [(W,14,[7,13,7]),(X,10,[8,10,6])]:
        report = _read(study.ROOT/'summary.json')
        assert report['protocol']==_hash(study.PLAN)
        rows = []
        for name,h in report['files'].items():
            f = study.ROOT/name
            assert _hash(f)==h
            rows.extend(_read(f)['rows'])
        assert len(rows)==n
        assert all(x['replayed'] for r in rows for x in r['results'])
        v = W.stats(rows,True)
        assert v==report['stats']['both'] and v['legal']==paid and v['lost'][1]==0


def test_public_outgoing_observation_and_causal_memory():
    assert K.target([[15,[0.,-.7,1.2,1.,3.,0.]]]) is None
    y = K.target([[18,[.1,-.4,1.1,-.5,3.,1.]]])
    t = (1.+np.sqrt(1.+19.62*.32))/9.81
    np.testing.assert_allclose(y,[.1-.5*t,-.4+3*t])
    x = np.array([1.,.2])
    m = K.Learner()
    assert not m.predict(x).any()
    m.update(x,y)
    assert np.linalg.norm(m.predict(x)-y)<np.linalg.norm(y)
    m.update(x,-y)
    assert not m.predict(x).any()


def test_outgoing_transfer_is_scored_before_learning():
    s = _read(K.ROOT/'summary.json')
    assert _hash(K.PLAN)==s['protocol']
    assert _hash(K.G.ROOT/'summary.json')==s['source']
    assert all(not v[2] for v in s['missing'])
    assert len(s['rows'])+len(s['missing'])==325
    assert s['stats']['advance'] and s['stats']['retain'][1]<s['stats']['retain'][0]
    for r in s['rows']:
        if r['i']==1:
            assert r['pred'][2]==r['pred'][0]
        if r['game']<12:
            assert r['pred'][4]==r['pred'][5]


def test_new_speed_target_opposes_braking_and_preserves_joint_cap():
    from scripts.experimental import tt764_depth_response as D
    m = W.P.Motor()
    for job in _read(W.PLAN)['jobs']:
        for c in job:
            pt = _read(Path(c['file']))['points'][c['point']]
            for k in c['legs']:
                w = pt['windows'][k]
                d,_,u,r = W.decode(m,w)
                if r['role']=='brake':
                    a,b = w['ticks'][9:11]
                    _,t,path = m.predict(b['x'],b['q'],a['q'],b['ref'],d)
                    target = D.boost(m,t,path)
                    assert abs(target).max()<=.40000001
                    np.testing.assert_allclose(target,-u,atol=1.e-9,rtol=0.)
                    return
    raise AssertionError('Missing brake examples')
