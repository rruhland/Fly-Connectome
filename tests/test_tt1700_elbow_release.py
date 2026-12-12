from pathlib import Path
import numpy as np
from scripts.experimental import tt1701_inverse_effect as G, tt1706_elbow_replay as Z
from scripts.experimental import tt1705_reversal_evidence as R
from scripts.experimental.tt4_transfer_trial import _hash,_read

A,T,U = Z.A,Z.T,G.T


def checked(module):
    d = _read(module.ROOT/'summary.json')
    assert _hash(module.PLAN)==d['protocol']
    assert all(_hash(Path(k))==v for k,v in _read(module.PLAN)['pins'].items())
    return d


def test_paired_effects_and_disjoint_launches():
    s = checked(U)
    rows = s['rows']
    assert _hash(U.DATA)==s['data']
    for key in ('launch','release'):
        assert {r[key] for r in rows[:122]}.isdisjoint(r[key] for r in rows[122:])
    with np.load(U.DATA) as data:
        y = data['legal']
        assert y.shape==(202,16)
        assert U.stats(y[:122])==s['stats']['train']
        assert U.stats(y[122:])==s['stats']['test']
        np.testing.assert_array_equal(y[:,0],[r['paid'] for r in rows])
        np.testing.assert_array_equal(data['trims'][1:6],-data['trims'][6:11])


def test_teacher_edits_and_public_readout():
    rows = _read(U.ROOT/'summary.json')['rows']
    s = checked(G)
    with np.load(U.DATA) as data:
        a = G.teach(data)
        z = G.forecast(rows,data['limits'])
    x = np.column_stack((np.array([r['early'] for r in rows]),z))
    edits = np.array([r['coef'] for r in s['rows']])
    y = np.array([r['legal'] for r in s['rows']])
    np.testing.assert_allclose(edits[:,1],a[122:],atol=1.e-10,rtol=0.)
    a[122:] = np.nan
    np.testing.assert_allclose(edits[:,4],G.edits(x,a,122),atol=1.e-10,rtol=0.)
    np.testing.assert_array_equal(edits[:,4],-edits[:,5])
    assert G.grade(y)==s['always'] and not s['passed']
    assert G.grade(np.where(np.array([r['alert'] for r in s['rows']])[:,None],y,y[:,:1]))==s['alert']


def test_reversal_kinematics():
    s = _read(R.ROOT/'summary.json')
    rows,pins = R.collect()
    assert pins==s['pins'] and len(rows)==56
    np.testing.assert_allclose([r['forward'] for r in rows],[r['forward'] for r in s['rows']],rtol=0,atol=1.e-10)
    d = R.stats(rows)
    assert len(d['pairs'])==15 and d['within_one']==52
    assert d['matched'][0]['paired']>.25 and d['matched'][1]['paired']<0


def test_pulse_clock_and_isolated_reissue():
    s = checked(T)
    for k,v in T.report(s['rows']).items():
        assert v==s[k]
    assert s['passed'] and s['stats']['all']['legal']==[27,30,27,28,33,33,24,29]
    x = [.32,-.63,.90,0.,-4.5,.2]
    assert T.clock(x)==13
    u = T.pulses(x)[4]
    assert not u[:,[0,1,3,4]].any()
    np.testing.assert_array_equal(np.flatnonzero(u[:,2])+6,[8,9,10,11])
    np.testing.assert_array_equal(u[2:6,2],[.16,.16,.16,.08])


def test_fresh_matched_prefixes_and_assay():
    live = _read(A.ROOT/'summary.json')
    assert A.report()==live and live['net']==1 and not live['passed']
    assert [v['commands'] for v in live['summary'].values()]==[4632,4821]
    assert all(v['rate']==1. and not v['stats']['zeros'] for v in live['summary'].values())
    assert all(r['matched'] for r in live['changes']) and len(live['changes'])==8
    assert all(_hash(Path(k))==v for k,v in _read(A.L.PLAN)['pins'].items())
    assert checked(Z)['errors']==[]
    d = _read(Z.ROOT/'options.json')
    assert d['source']==_hash(Z.ROOT/'summary.json') and d['audit']==_hash(A.ROOT/'summary.json')
    assert d['stats']==T.stats(d['rows'])
    assert d['matched']==Z.compare(d['rows'],live['changes'])
    assert [r['launch'] for r in d['matched'] if r['live']!=r['tape']]==[7346]


def test_one_native_save_needs_both_phases():
    from scripts.experimental import tt1707_feedback_split as V
    s = checked(V)
    codes,actions = V.batch(*[np.array(s[k]) for k in ('prior','pulse','live')])
    assert np.array_equal(codes,s['codes'])
    assert len(actions)==128 and np.all(np.abs(actions)<=.8)
    assert s['legal']==[bool(c[0] and c[1]) for c in codes]
    assert sum(s['legal'])==32
