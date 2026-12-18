import numpy as np
from scripts.continual import portable_response as mem,intercept


def test_no_command_and_step_response():
    s = mem.Observer(np.ones((5,mem.K)),np.ones(mem.K))
    q = np.arange(5.)
    s.observe(q)
    for v in s.predict().values():
        np.testing.assert_array_equal(v,q)
    s.advance(np.ones(5)*mem.UNIT)
    p = s.predict()
    np.testing.assert_allclose(p['table'],q+mem.UNIT)
    np.testing.assert_array_equal(p['hold'],q)
    s.observe(q+mem.UNIT)
    s.advance(np.ones(5)*mem.UNIT)
    assert np.all(s.predict()['cold']>q+mem.UNIT)


def test_interval_sums():
    s = mem.Observer(np.eye(5,mem.K),np.zeros(mem.K))
    s.observe(np.zeros(5))
    s.advance(np.ones(5)*mem.UNIT)
    s.advance(np.zeros(5))
    np.testing.assert_array_equal(s.predict()['table']/mem.UNIT,[1,1,0,0,0])
    s.observe(np.zeros(5))
    s.advance(np.zeros(5))
    np.testing.assert_array_equal(s.predict()['table']/mem.UNIT,[0,0,1,0,0])


def test_query_only_low_descending():
    q = np.array([.2,.9,.36,-.1,-3.,-1.,1.])
    p = intercept.key(q,'earlier')
    assert p[1]>q[1] and p[2]<q[2] and p[5]>q[5]
    q[5] = 1.
    for k in intercept.ROLES:
        np.testing.assert_array_equal(intercept.key(q,k),q)
