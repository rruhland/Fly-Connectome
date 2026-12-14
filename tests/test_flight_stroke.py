import numpy as np

from scripts.continual import stroke_report as report
s = report.study


def test_conditional_readout_agrees_with_joint_least_squares():
    rng = np.random.default_rng(99)
    x = rng.normal(size=(25,7))
    y = rng.normal(size=(25,6))
    d = rng.normal(size=(25,3))
    gram = x@x.T
    coef = np.linalg.solve(gram+.12*np.eye(len(x)), y)
    projected, weights = s.fit(gram,d,coef)
    z = np.c_[x,d]
    full = np.linalg.solve(z.T@z+np.diag([.12]*7+[1.]*3),z.T@y)
    xn, dn = rng.normal(size=(8,7)), rng.normal(size=(8,3))
    k = xn@x.T
    np.testing.assert_allclose(k@coef + (dn-k@projected)@weights, np.c_[xn,dn]@full,atol=1e-10)


def test_no_change_when_remaining_signal_zero_and_offsets_bounded():
    model = np.eye(3), np.ones((3,6))
    x = np.array([.01,.03,.03])
    for sign in (-1,1):
        zero = s.change(x,np.zeros(3),sign,s.fold(x,sign),model)
        np.testing.assert_array_equal(zero, np.zeros(6))
        change = s.change(x,np.zeros(3),sign,np.zeros(3),model)
        np.testing.assert_allclose(abs(change), s.LIMIT)


def test_all_native_assignments_and_negative_decision():
    d = report.report()
    assert d == report.read(s.ROOT/'results.json')
    assert not d['advance'] and not d['hindsight_gain']
    for mode, val in d['panels']['all'].items():
        if mode=='original':
            assert val['nominal']['count']==5 and val['paired']['count']==3
        else:
            assert val['changed']==20 and val['nominal']==dict(count=4,gained=0,displaced=1)
    a = report.read(s.ROOT/'native.json')
    assert np.max(np.abs([r['delta'] for r in a['rows']])/s.LIMIT)<=1.
