from pathlib import Path
import numpy as np

from scripts.experimental import tt1381_motor_readout as E, tt1382_measure_response as D
from scripts.experimental import tt1383_local_response as L, tt1384_edge_residual as R
from scripts.experimental import tt1387_native_block as N, tt1389_native_direction as A
from scripts.experimental.tt4_transfer_trial import _hash, _read

B,M = E.B,N.M


def test_fit_and_forward_response():
    report = _read(B.ROOT/'summary.json')
    assert report['model']==_hash(B.MODEL)
    assert report['stats']['passed']==[False,True,False]
    assert not report['stats']['memory']
    train = {r['launch'] for r in _read(B.PLAN)['train']}
    assert train.isdisjoint(r['launch'] for r in B.sources())
    err = np.array([r['errors'] for r in report['rows']])
    np.testing.assert_allclose(np.sqrt(np.mean(err**2,axis=0)),report['stats']['rms'])
    model = E.compressed()
    with np.load(B.MODEL) as f:
        large = [f['larger_'+k] for k in 'abw']
    s = np.random.default_rng(1380).normal(0,.025,size=(6,25))
    u = s[:,15:20]*.7
    result = B.response(s,u,large)
    np.testing.assert_allclose(B.H.step(s[:,:15],u,model),result[:,:15],atol=1.e-12)
    y,op = L.propagate(s[0,:15],u[0],model)
    np.testing.assert_allclose(y,result[0,:15],atol=1.e-12)
    z = np.r_[s[0,:15],u[0]]
    def move(d):
        return B.H.step(d[None,:15],d[None,15:],model)[0]
    diff = np.stack([(move(z+h)-move(z-h))/2.e-7 for h in np.eye(20)*1.e-7])
    np.testing.assert_allclose(op.T,diff,atol=1.e-7)


def test_edge_fraction_and_awards():
    saved = _read(R.ROOT/'summary.json')
    assert R.describe(saved['rows'])==saved['stats']
    assert len({r['source'] for r in saved['rows']})==51
    assert saved['stats']['matched']==saved['stats']['actual']['n']==14
    assert saved['stats']['actual']['fraction'][1]>.97
    assert saved['stats']['other']['large']==0
    assert all(_hash(Path(f))==v for f,v in saved['pins'].items())
    rows = _read(D.ROOT/'summary.json')['rows']
    assert sum(r['changed'] for r in rows)==22
    assert all(r['legal'][0]==r['legal'][1] for r in rows)


def test_practice_selection_and_disjoint_launches():
    rows = _read(M.D.ROOT/'summary.json')['rows']
    assert all(M.D.left(r['onset']) for r in rows)
    assert not {r['launch'] for r in rows[:7]}&{r['launch'] for r in rows[7:]}
    p = _read(M.PLAN)
    np.testing.assert_array_equal(p['candidates'],M.proposals())
    scores = _read(M.ROOT/'summary.json')
    i = M.rank(scores['training'])
    assert scores['stats']['selected']==p['candidates'][i]
    assert M.stats(scores['training'])['centered_wins'][i]==4
    assert not scores['stats']['passed']
    assert not _read(A.A.ROOT/'summary.json')['passed']
    model = _read(A.A.PLAN)['model']
    for r in rows:
        params = A.A.policies(model,r['onset'])
        np.testing.assert_allclose(params[0],model['base'])
        np.testing.assert_allclose(params[1]+params[3],2*params[0])
        assert abs(params[1,2]-params[0,2])<=.1200001
        np.testing.assert_array_equal(params[2],A.A.policies(model,rows[0]['onset'])[2])


def test_hashed_trials_and_live_commands():
    for f in (B,E,D,L,M.D,M,N,A.A,A):
        assert all(_hash(Path(k))==v for k,v in _read(f.PLAN)['pins'].items())
        if f!=E:
            assert _read(f.ROOT/'summary.json')['protocol']==_hash(f.PLAN)
    for experiment in (N,A):
        rows = _read(experiment.ROOT/'summary.json')['rows']
        assert len(rows)==18
        for i,r in enumerate(rows):
            f = experiment.ROOT/f'case-{i:02}.json.gz'
            assert r['digest']==_hash(f)
            v = _read(f)
            assert v['base']['legal']==r['prior']
            assert r['live']==[b['replay']['legal'] for b in v['branches']]
            for b in v['branches']:
                assert N.R.digest_json(b['tape'])==b['replay']['commands']
                u = np.asarray(b['tape'])
                assert abs(u).max()<=.80000001 and not u[:,5].any()
