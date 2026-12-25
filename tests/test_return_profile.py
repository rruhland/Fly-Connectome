import numpy as np
from scripts.continual import return_profile as study


def test_reach_in_30_intervals():
    old = np.array([34,-34,34,-33,17])*study.STEP
    goal = np.array([0,11,-11,11,0])*study.STEP
    for name in study.NAMES[1:]:
        u = study.commands(name,old,goal)
        assert u.shape==(30,5)
        np.testing.assert_array_equal(u[-1],goal)
        assert np.max(abs(np.diff(u,axis=0,prepend=old[None,:])))<=2*study.STEP
        np.testing.assert_array_equal(study.commands(name,goal,goal),np.tile(goal,(30,1)))


def test_regrade():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['data']).items())
    assert len({r['seed'] for r in d['data']})==28
    assert all(set(r['cases'])==set(study.NAMES) for r in d['data'])
