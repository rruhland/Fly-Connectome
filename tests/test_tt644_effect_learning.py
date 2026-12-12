import numpy as np
from scripts.experimental import tt644_transfer as F
from scripts.experimental.tt4_transfer_trial import _read


def test_calibrated_scorer_was_measured_on_all_offers():
    s = _read(F.T.T.ROOT/"summary.json")
    assert sum(v["total"] for v in s["metrics"].values())==326
    assert all(d["observed"]==d["total"] for d in s["metrics"].values())
    assert len(s["changes"])==42 and len({v["pair"] for v in s["changes"]})==21


def test_opposite_motor_effect_opposite_update():
    f = np.ones((1,1))
    m = np.array([[[1.,0.,0.,0.,0.],[0.,1.,0.,0.,0.]]])
    correction = np.array([[.4,-.1]])
    a = F.train(f,m,correction)
    np.testing.assert_array_equal(F.train(f,-m,correction),-a)
    assert a[0,0]>0 and a[1,0]<0 and not np.any(a[2:])


def test_protecting_paid_examples_reduces_extrapolation():
    m = np.tile(np.eye(2,5),(2,1,1))
    a = F.train(np.ones((1,1)),m[:1],np.ones((1,2)))
    b = F.train(np.ones((2,1)),m,np.array([[1.,1.],[0.,0.]]))
    assert 0<np.linalg.norm(b)<np.linalg.norm(a)


def test_missing_separation_cannot_create_a_signed_effect():
    f = np.zeros((11,9))
    f[:6,1] = 1
    f[:6,3] = 4
    f[:,7] = 1
    _,present,m = F.T.responses(f)
    assert present and not m.any()
