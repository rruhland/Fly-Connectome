import numpy as np
from scripts.continual import roll_scale_score as s


def test_inverse_with_independent_nuisance():
    model = dict(base=np.zeros(2),readout=np.array([[1.,-1.],[0.,1.]]),
                 metric=np.eye(2),action=np.array([0,1,-1]),
                 x=np.array([[0.,0.],[1.,0.],[-1.,0.]]),
                 y=np.array([[1.,1.],[2.,1.],[0.,1.]]))
    q = np.array([[.5,0.],[1.5,1.],[-1.55,0.],[3.,0.],[np.nan,.5]])
    scaled,nearest,_ = s.predict(model,q)
    np.testing.assert_array_equal(scaled,[1,1,-3,3,0])
    assert nearest[-1]==0


def test_disjoint_launches_and_actions():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    rows = s._read(s.sim.BASE.ROOT/'cases.json')['rows']
    assert set(r['launch']).isdisjoint(x['launch'] for x in rows[61:148])
    assert set(r['launch'][:55]).isdisjoint(r['launch'][55:])
    assert not r['excluded']
    for groups in r['sections'].values():
        for group in groups.values():
            for k,row in group.items():
                assert row['stable']<=row['legal']<=group['any']['legal']
                if k!='any':
                    assert row['stable']==group['fixed0']['stable']+row['added']-row['lost']
            assert group['exact']['mae_rad']==0
