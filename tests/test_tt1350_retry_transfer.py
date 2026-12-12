from pathlib import Path
import numpy as np
from scripts.experimental import tt1350_retry_transfer as T, tt1335_vector_practice as V
from scripts.experimental import tt1325_delayed_sight as D, tt1315_spin_audit as A
from scripts.experimental.tt4_transfer_trial import _read, _hash


def checked(module):
    p = _read(module.PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    z = _read(module.ROOT/'summary.json')
    assert z['protocol']==_hash(module.PLAN)
    return p,z


def test_recorded_spin_and_directions():
    z = _read(A.ROOT/'summary.json')
    assert z['script']==_hash(Path(A.__file__))
    assert z['ace_data_sha256']==A.SHA256
    assert all(_hash(Path(f))==h for f,h in z['tapes'].items())
    assert z['max_endpoint_error_m']<1.e-7
    assert z['replies']['departures']['sidespin_20_rad_s']==0
    assert z['replies']['changes']['n']==22
    assert all(v['bounces']==34 and v['net_or_clamp']==0 for v in z['spin_ablation'].values())
    np.testing.assert_allclose(A.frame([0.,-4.,1.])[0],[1.,0.,0.])


def test_delayed_image_and_shared_inverse():
    p,d = checked(D)
    y = np.array([r['legal'] for r in d['rows']])
    assert y.shape==(44,3) and y.sum(0).tolist()==d['stats']['legal']==[24,23,18]
    assert not d['stats']['advance']
    p,v = checked(V)
    z = np.array(v['z'])
    for i,h in enumerate(v['history']):
        np.testing.assert_allclose(z[i]+V.fit(h,v['step']),z[i+1],atol=1.e-10)
    np.testing.assert_array_equal(z[1:4],-z[4:])
    assert np.array([r['refreshed'] for r in v['rows']]).sum(0).tolist()==v['scores']
    assert not v['passed']


def test_retry_rank_and_stopping():
    p,z = checked(T)
    w,y = T.pools(_read(T.M.HISTORY))
    assert len(w)==p['prior_size']==571
    assert T.rank(w,y)==p['warm']
    train = set(_read(T.M.PLAN)['train'])
    for r in z['rows']:
        assert r['launch'] not in train and not r['original']
        for t in r['tries'].values():
            assert len(t['legal'])==T.BUDGET
            assert t['attempts']==(t['legal']+[True]).index(True)+1
    assert T.summarize(z['rows'])==z['overall']
    assert z['overall']['solved']==[2,3,3,5] and not z['passed']
