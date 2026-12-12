from pathlib import Path
import sys
import numpy as np
from scripts.experimental.tt4_transfer_trial import _hash,_read

_limit = sys.getrecursionlimit()
sys.setrecursionlimit(max(5000,_limit))
from scripts.experimental import tt2082_depth_audit as H, tt2072_credit_transfer as B, tt2074_phase_practice as T
sys.setrecursionlimit(_limit)
C,L,A = T.C,T.L,H.A


def check(p):
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())


def test_guard_games():
    for mode in A.P.MODES:
        check(_read(A.P.ROOT/mode/'protocol.json'))
    s = _read(A.ROOT/'summary.json')
    check(s)
    assert s==A.report() and not s['guard_passed']
    assert s['recoveries']==[4537,7267]
    assert sum(v['commands'] for v in s['summary'].values())==20481
    assert s['summary']['online']['bounce']['earned']==[21,32]
    assert [r['launch'] for r in s['summary']['initial']['missing']]==[14180]


def test_chosen_credit_only():
    check(_read(B.PLAN))
    rows,x,y,q,out = B.task()
    with np.load(B.DATA) as data:
        models = data['models']
    np.testing.assert_allclose(models,B.train(rows,x,y),atol=1.e-12)
    s = _read(B.ROOT/'summary.json')
    assert s==B.report() and not s['passed']
    decisions = s['results']['online']['actions']
    out[np.arange(len(out)),1-np.array(decisions)] ^= True
    assert B.evaluate(q,out,models)['online']['actions']==decisions


def test_protected_center():
    noise = np.broadcast_to(np.arange(6)[None,:,None],(1,6,10))
    center = np.zeros((1,10))
    obs = np.zeros((1,5,6))
    obs[:,0] = 1
    obs[:,1] = -np.arange(6)-2
    assert (C.update(center,noise,obs,'protect')<L.update(center,noise,obs[:,:3])).all()
    obs[:,0,0] = 0
    np.testing.assert_array_equal(C.update(center,noise,obs,'protect'),L.update(center,noise,obs[:,:3]))


def test_practice_reconstruction():
    x,z0,_ = L.get_base()
    for module in (C,T):
        check(_read(module.PLAN))
        s = _read(module.ROOT/'summary.json')
        assert s==module.report() and not s['passed']
        with np.load(module.DATA) as d:
            nominal = iter(d['records'])
            def read(batch):
                return next(nominal).transpose(0,2,1,3).reshape(len(x),5,batch.shape[1])
            if module is C:
                _,models = C.practice(x,z0,read)
            else:
                shifts = iter(d['off'])
                def replay(batch,phase):
                    if phase==(0,):
                        return read(batch)
                    assert phase==(-1,1) and batch.shape==(len(x),4,10)
                    a = np.zeros((len(x),5,8))
                    a[:,0] = next(shifts).reshape(len(x),8)
                    return a
                _,_,models = T.learn(x,z0,replay)
            for key in ('base','coef'):
                np.testing.assert_allclose([m[key] for m in models],d[key],atol=1.e-12)


def test_measured_depth():
    for mode in H.P.MODES:
        check(_read(H.P.ROOT/mode/'protocol.json'))
    s = _read(H.ROOT/'summary.json')
    check(s)
    assert s==H.report() and not s['partner_passed']
    online = s['summary']['online']
    assert online['first_cue']['caught']==6 and not online['first_cue']['false']
    assert online['bounce']['deep']==[0,6] and online['bounce']['deep_touches']==6
    assert online['families']['depth']['fallback']==1
    assert online['bounce']['changes']['rise']==[0,0]
    for d in s['summary'].values():
        assert d['rate']==1.
        for r in d['receipts']:
            if r['proof']:
                assert r['proof']['bounce_error']<2.e-5


def test_deep_practice():
    from scripts.experimental import tt2084_deep_block as M
    Z = M.Z
    check(_read(Z.PLAN))
    check(_read(M.PLAN))
    captures = _read(Z.ROOT/'summary.json')
    assert captures['protocol']==_hash(Z.PLAN) and captures['fixture']==_hash(Z.DATA)
    assert not captures['errors']
    assert _read(Z.ROOT/'paired.json')==dict(cuts=_hash(Z.ROOT/'summary.json'),data=_hash(Z.ROOT/'paired.npz'))
    summary = _read(M.ROOT/'summary.json')
    assert summary==M.report()
    assert len(summary['prior'])==15 and len(summary['held'])==6
    assert not set(summary['prior'])&set(summary['held'])
    assert summary['earlier_coverage']==3 and summary['earlier_best']==2
    with np.load(M.DATA) as d:
        for mode in M.MODES:
            it = iter(d[mode+'_history'])
            z,_ = M.learn(lambda batch:next(it))
            np.testing.assert_allclose(z,d[mode],atol=1.e-12)
        np.testing.assert_array_equal(d['indices1'],[i for i,r in enumerate(
            _read(H.ROOT/'summary.json')['summary']['online']['receipts']) if (r['public_depth'] or 0)>=1.1])
