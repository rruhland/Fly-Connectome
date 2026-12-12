import numpy as np
from scripts.experimental import tt651_response_transfer as R
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_symmetric_sights_do_not_cross_the_table():
    rho = np.ones(21)
    x = np.array([0.,-1.,.783,.6,-4.,1.])
    v = R.T.shift(x,rho)
    assert min(x[2]-v[2],x[2]+v[2])>=.781
    assert np.linalg.norm(v[:3]+.11*v[3:])<=.0600001
    np.testing.assert_array_equal(R.T.shift(x,-rho),-v)


def test_teacher_keeps_base_and_respects_rate_limits():
    u = np.tile([.8,-.8,.1,-.1,0.,0.],(10,1))
    a = R.T.options(u,0)
    assert a.shape==(33,10,6) and np.abs(a).max()<=.8
    np.testing.assert_array_equal(a[0],u)
    np.testing.assert_array_equal(a[:,6:],np.broadcast_to(u[6:],(33,4,6)))
    assert not a[:,:,5].any()


def test_paired_regression_responds_to_opposite_inputs():
    x = np.array([[[-1.,0.],[1.,0.]]])
    y = np.ones((1,2,10,6))
    y[:,0] *= -1
    predict = R.train(x,y)
    np.testing.assert_allclose(predict(np.zeros(2)),0.,atol=1.e-12)
    assert (predict(x[0,0])<0.).all() and (predict(x[0,1])>0.).all()


def test_endpoint_training_excludes_center_and_half_shift():
    s = _read(R.T.ROOT/"summary.json")
    assert len(s["files"])==59
    for f,digest in s["files"].items():
        path = R.T.ROOT/f
        assert _hash(path)==digest
        r = _read(path)
        assert len(r["train"])==2 and [v["t"] for v in r["test"]]==[-.5,.5,0.]
        for v in r["train"]:
            assert v["legal"][v["pick"]]==any(v["legal"])
