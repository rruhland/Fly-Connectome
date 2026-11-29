from types import SimpleNamespace

import numpy as np

from scripts.experimental import tt163_reachable_retrieval as t


def test_issued_contrast_respects_limits_and_signed_slew():
    goals = np.ones((2,21,6))
    goals[1] *= -1.
    stride = np.full(6,.1)
    initial = np.zeros(6)
    limit = np.full(6,.22)
    u = t.issued(goals,initial,stride,-limit,limit)
    assert u.shape==(2,21,5)
    np.testing.assert_allclose(u[0,:3,0],[.8,.8,.6])
    np.testing.assert_allclose(u[1,:,0],-u[0,:,0])
    np.testing.assert_array_equal(u[:,3:],0.)


def test_retrieval_coverage_keeps_same_bank_and_matches_blind_slots():
    shape=np.zeros((21,6))
    paths=[shape.copy() for _ in range(13)]
    for k in range(13):
        if k>=7:paths[k][:,k%5] = np.linspace(.01,float(k)/4,21)
        else:paths[k][:,0]=np.linspace(0.,.01*k,21)
    fixed = [(g,True) for g in paths]
    a=SimpleNamespace(priors=SimpleNamespace(priors=lambda x,q,r,n:fixed[:n],
           rows=[],online=[(np.zeros(16),g,k) for k,g in enumerate(paths)]))
    stride=np.full(6,.087)
    lo,hi=-np.ones(6)*4,np.ones(6)*4
    traces={}
    for arm in t.MODES:
        picker=t.Cover(a,arm,(stride,lo,hi))
        z=picker.select(np.zeros(6),np.zeros(6),np.zeros(6),7,20)
        assert len(z)==7
        traces[arm]=picker.log[0]
    d,c,s=traces['diverse'],traces['blind'],traces['stock']
    assert d['changed']>=1
    assert d['actual'][:2]==s['actual'][:2]==c['actual'][:2]==[0,1]
    assert [i for i,j in enumerate(d['actual']) if i!=j] == [i for i,j in enumerate(c['actual']) if i!=j]
    assert d['neighborhood']>s['neighborhood']
    assert s['actual']==list(range(7))


def test_first_decision_receipts_share_seed_slots_and_exact_incoming():
    s=t._read(t.GATE)
    p=t._read(t.PLAN)
    assert s['complete'] and s['protocol']==t._hash(t.PLAN)
    assert [r['spec'] for r in s['rows']]==p['cases']
    for r in s['rows']:
        old,new,blind=(r['arms'][k] for k in t.MODES)
        assert len({v['choose'][0]['rng'] for v in (old,new,blind)})==1
        assert new['actions'][:r['spec']['tick']]==old['actions'][:r['spec']['tick']]==blind['actions'][:r['spec']['tick']]
        assert len(new['select'])==len(blind['select'])
        if new['select']:
            d,b=(v['select'][0] for v in (new,blind))
            assert d['wanted']==b['wanted']
            assert [j for j,k in enumerate(d['actual']) if j!=k]==[j for j,k in enumerate(b['actual']) if j!=k]
        assert t.qualified(old,new)==r['diverse']
        assert t.qualified(blind,new)==r['over_blind']
