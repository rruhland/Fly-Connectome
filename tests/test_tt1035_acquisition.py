"""A practice award, a perturbation and a public intervention are different tests."""
from pathlib import Path
import numpy as np
from scripts.experimental import (
    tt1035_teacher_feedback as T, tt1036_bounded_teacher as B,
    tt1037_practice_cuts as P, tt1038_motion_rehearsal as M,
    tt1039_public_rates as R,
)
from scripts.experimental.tt4_transfer_trial import _hash, _read


def verified(module):
    s = _read(module.ROOT/'summary.json')
    assert _hash(module.PLAN)==s['protocol']
    assert all(_hash(Path(k))==v for k,v in _read(module.PLAN)['pins'].items())
    return s


def test_practice_cuts():
    t = verified(T)
    assert t['record']==_hash(T.RECORD)
    with np.load(T.RECORD) as measurement, np.load(T.F.FIXTURE) as old:
        np.testing.assert_array_equal(measurement['legal'], _read(T.F.ROOT.parent/'tt1008_dilation/summary.json')['prior'])
        assert (measurement['legal']==old['legal']).sum()==t['agree']==52
        assert np.flatnonzero(~old['legal']).tolist()==t['missed']
        assert not measurement['legal'][t['missed']].any()
        assert measurement['approach'][t['missed'],-1].sum()==16
    s = verified(P)
    assert s['public']==_hash(P.OBS) and s['training']==_hash(P.REF)
    with np.load(P.REF) as ref, np.load(P.OBS) as public:
        assert s['differences']==[[],[]] and ref['legal'].sum()==s['native']==28
        assert ref['state'].shape[:2]==(45,2)
        assert public['observations'].shape==(45,10,18)
        other = {k for k,x in B.contexts()}
        assert not other.intersection(public['launch'])


def test_rate_inverse_closes_the_linear_loop():
    with np.load(T.F.TEST) as f:
        gain,stride = f['gain'],f['stride']
    with np.load(B.B.V.P.RESPONSE) as f:
        w = f['w']
    a,b = B.Body.dynamics(w)
    op,Q = B.operators(12,gain,stride,w)
    rates = np.random.default_rng(1036).normal(0.,.1,60)
    state = np.zeros(15)
    for j,drive in enumerate((Q@rates).reshape(-1,5)):
        u = drive-gain@state
        np.testing.assert_allclose(u,rates[5*j:5*j+5],atol=1e-12)
        state = a@state+b@(stride[:5]*u)
        np.testing.assert_allclose(state[:5],op[j+1]@rates,atol=1e-12)


def test_trial_counts_and_first_awards():
    for module,field,key,budget,first,expected in [
            (B,'lessons','history',64,[7,10,11,11],10),
            (M,'practice','steps',40,[8,10,10,10],9)]:
        s = verified(module)
        assert _hash(module.ROWS)==s[field]
        log = _read(module.ROWS)
        assert s['protocol']==log['protocol']
        rows = log['rows']
        assert len(set(r['launch'] for r in rows))==len(rows)
        lengths = []
        for r in rows:
            entries = r[key][int(module is B):]
            assert 1<=len(entries)<=4 and not any(e['legal'] for e in entries[:-1])
            assert entries[-1]['legal']==r['solved']
            assert len(r['stable'])==8*int(r['solved'])
            for entry in entries:
                assert np.asarray(entry['drive']).shape==(32,5)
            lengths.append(len(entries))
        assert sum(lengths)==s['attempts']==budget
        assert [sum(1 for n,r in zip(lengths,rows) if n<=k and r['solved']) for k in range(1,5)]==s['by_attempt']==first
        assert [r['i'] for r in rows if r['solved']]==s['solved']
        assert [r['i'] for r in rows if sum(r['stable'])>=6]==s['robust']
        assert len(s['robust'])==expected
        assert not s['advance']


def test_counterfactual_encoder_residual():
    m = B.model()
    rng = np.random.default_rng(1038)
    with np.load(P.OBS) as f:
        h = f['observations'][0]
        args = f['gain'],h[1,6:12],h[0,6:12],h[1,12:],f['stride']
    trace = rng.normal(size=(9,17))*.1
    trace[0,6:11] = args[1][:5]
    drives = rng.normal(size=(2,8,5))*.25
    path = M.path(m,args,dict(trace=trace),drives,8,True)
    np.testing.assert_allclose(path[0],trace[:,6:11],atol=1e-12)
    assert not np.allclose(path[0],path[1])


def test_public_rate_scores():
    s = verified(R)
    y = np.array(s['legal'])
    paid = np.array([r['paid'] for r in s['cases']])
    assert np.array_equal(y[:,0], _read(R.R.SUMMARY)['teacher_original'])
    valid = y[:,0]==paid
    assert valid.sum()==s['stats']['agreements']==76
    assert np.flatnonzero(~valid).tolist()==s['differences']==[13]
    assert y[valid].sum(0).tolist()==s['stats']['wins']==[55,56,50,51]
    assert y[valid&~paid].sum(0).tolist()==s['stats']['saved']==[0,2,1,1]
    assert (~y[valid&paid]).sum(0).tolist()==s['stats']['lost']==[0,1,6,5]
    assert not s['stats']['advance']
