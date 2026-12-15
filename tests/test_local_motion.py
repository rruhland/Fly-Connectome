import numpy as np
from scripts.continual import local_motion as memory,local_motion_score as score


def test_neighbors_are_rebuilt_when_new_motion_arrives():
    m = memory.Memory('local')
    rng = np.random.default_rng(5)
    q = rng.normal(0,.01,(5,20,5))
    r = rng.normal(0,.01,(5,20,5))
    m.update(q[0],r[0])
    m.build()
    assert m.fit[0][0].n==18
    m.update(q[1:],r[1:])
    assert m.fit is None
    m.build()
    assert m.fit[0][0].n==90
    a = memory.Memory('local')
    a.update(q,r)
    params = q[:,0],q[:,1],r[:,0],r[:,1],r[:,2]
    np.testing.assert_allclose(m.step(*params),a.step(*params))


def test_only_direction_passes_both_clocks():
    assert score.report()['passed']==['face']
