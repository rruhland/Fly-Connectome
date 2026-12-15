import numpy as np
from scripts.continual import paired_grip_score as s


def test_segment_ends_and_projection():
    x = np.array([[0.,0.],[1.,2.]])
    y = np.array([[1.,0.],[1.,2.]])
    q = np.array([[-1.,0.],[.5,1.],[2.,0.]])
    np.testing.assert_allclose(s.distance(x,y,q,np.eye(2)),[[1.,8.],[1.,1.25],[1.,5.]])


def test_rotation_invariance_in_plane():
    m = np.zeros((288,384),bool)
    m[140:160,190:241] = True
    m[150:165,185:193] = True
    np.testing.assert_allclose(s.describe(m),s.describe(m[::-1,::-1]),atol=1.e-10)


def test_fresh_and_development():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert r['development']['full']['correct']==12 and not r['advance']
    assert r['fresh']['nearest']['correct']==18
    assert r['fresh']['full']['correct']==14
