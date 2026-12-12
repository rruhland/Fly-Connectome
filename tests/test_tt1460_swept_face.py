from pathlib import Path

import numpy as np

from scripts.experimental import tt1460_swept_face as S


def test_individual_stroke_matches_training_batch():
    coef = S.R.Arm().coef
    params = S.parameters()
    limits = (np.full(5,5.2/60), np.array([-1.9,-1.74,-1.69,-1.65,-2.74]),
              np.array([1.9,1.74,1.69,1.65,2.74]))
    for side in (-1,1):
        ref = [side*.8,-1.7,-1.4,.72,-.6-side*.5]
        x = [-side*.3,-1.15,.93,0.,-4.,1.5]
        u = S.finish(x,ref,limits,coef,params)
        assert u.shape == (128,30,5)
        assert np.max(np.abs(u)) <= .8 and not u[:,12:].any()
        states = ref+np.cumsum(u*limits[0],axis=1)
        assert np.all(states>=limits[1]-1.e-10)
        assert np.all(states<=limits[2]+1.e-10)
        np.testing.assert_allclose(u[41], S.finish(x,ref,limits,coef,params[41])[0])


def test_leave_entire_release_out():
    def entry(i, finger, paid):
        return dict(launch=i,release=finger,legal=paid,features=[0.,1.])
    case = entry(1,'a',[1,0])
    rows = [case,entry(1,'b',[1,0]),entry(2,'a',[1,0]),entry(3,'c',[0,1])]
    assert S.choose(rows,case)==[0,1,1]
    for r in rows[:3]:
        r['legal'] = [0,1]
    assert S.choose(rows,case)==[0,1,1]


def test_receipt_and_baselines():
    config, result = S._read(S.PLAN), S._read(S.ROOT/'summary.json')
    assert result['protocol']==S._hash(S.PLAN)
    assert all(S._hash(Path(f))==h for f,h in config['pins'].items())
    np.testing.assert_allclose(config['params'],S.parameters())
    prior = {r['prefix']:r['paid'] for r in S._read(S.D.ROOT/'summary.json')['rows']
             if r['family']!='other'}
    assert len(result['rows'])==len(prior)==31
    assert prior=={r['prefix']:r['legal'][0] for r in result['rows']}
    assert all(len(r['legal'])==129 for r in result['rows'])
    for k,v in S.report(result['rows']).items():
        assert result[k]==v


def test_external_selection():
    from scripts.experimental import tt1461_sweep_transfer as T
    train = S._read(S.ROOT/'summary.json')['rows']
    result = S._read(T.ROOT/'summary.json')
    assert result['protocol']==S._hash(T.PLAN)
    assert all(S._hash(Path(f))==h for f,h in S._read(T.PLAN)['pins'].items())
    for r in result['rows']:
        assert r['prior_prefix']==any(t['prefix']==r['prefix'] for t in train)
        assert r['pick']==S.choose(train,dict(r,features=np.zeros_like(train[0]['features'])))[1]
    fresh = [r for r in result['rows'] if not r['prior_prefix']]
    assert len({r['prefix'] for r in fresh})==len(fresh)==36
    assert T.stats(fresh)==result['groups']['both']
    assert not result['passed']
