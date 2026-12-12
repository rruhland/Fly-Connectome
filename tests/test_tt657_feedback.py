import numpy as np
from scripts.experimental import tt657_contrast_memory as M, tt654_track_donor as tracking
from scripts.experimental.tt4_transfer_trial import _read, _hash

B = tracking.B
T = B.T


def test_intervention_reissues_both_native_postures():
    p = _read(T.PLAN)
    s = _read(T.ROOT/"summary.json")
    assert s["protocol"]==_hash(T.PLAN)
    assert len(s["files"])==59
    for name,digest in s["files"].items():
        f = T.ROOT/name
        assert _hash(f)==digest
        r = _read(f)
        assert r["arrival"]==p["cases"][r["i"]]["arrival"]
        assert [v["x"] for v in r["history"]["stock"]]==[v["x"] for v in r["history"]["guide"]]
        old = _read(T.source(r["i"]))
        assert len(r["rows"])==6
        for v in r["rows"]:
            assert v["results"]["own"]["events"]==old["results"][v["dst"]][v["finish"]]["events"]


def test_zero_posture_difference_preserves_feasible_joint_path():
    stride,lo,hi = limits = T.D.prior.limits()
    q = (lo+hi)/2
    state = dict(q=q.tolist(),ref=q.tolist())
    u = np.random.default_rng(52).uniform(-.2,.2,(16,6))
    u[:,5] = 0.
    for mode in T.MODES:
        np.testing.assert_allclose(T.transfer(u,mode,state,state,limits),u,atol=1.e-12)
    assert np.all(stride>0.)


def test_response_obeys_reference_and_increment_identity():
    rng = np.random.default_rng(53)
    w = np.array(_read(B.MODEL)["w"])
    a,b = B.dynamics(w)
    z = rng.normal(size=15)
    dr = rng.normal(size=5)
    v = a@z+b@dr
    np.testing.assert_allclose(v[:5]-z[:5],v[5:10])
    np.testing.assert_allclose(v[:5]+v[10:],z[:5]+z[10:]+dr)
    np.testing.assert_allclose(v[5:10],np.r_[z,dr]@w)


def test_measured_feedback_is_bounded_and_zero_error_is_identity():
    gain = np.array(_read(B.MODEL)["gain"])
    u = np.array([.8,-.8,.6,.1,-.3,0.])
    for role in ("feedback","lag"):
        np.testing.assert_array_equal(tracking.active(role,u,gain,np.zeros(15)),u)
        v = tracking.active(role,u,gain,np.ones(15))
        assert np.max(abs(v))<=.8 and v[5]==0.


def test_closed_loop_scoring_checked_against_prefixes():
    z = _read(M.F.ROOT/"summary.json")
    assert z["protocol"]==_hash(M.F.PLAN)
    assert z["passed"] and z["labels"]==296 and z["controls"]>=2900 and z["max_error"]<1.e-7
    assert M.F.inject(M.F.CPP.read_text()).count(M.F.FEEDBACK)==1


def test_reversing_experience_reverses_the_lesson():
    labels = np.zeros(21)
    labels[1] = 1
    correction = M.effect(2,labels)
    assert np.linalg.norm(correction)>0
    np.testing.assert_allclose(M.effect(2,1-labels),-correction)
    np.testing.assert_array_equal(M.effect(2,np.ones(21)),np.zeros(10))
    d = M.modify(np.zeros((10,5)),correction[None,:])
    assert not d[0,6:].any()


def test_recursive_updates_equal_batch_kernel_solve():
    model = M.Memory()
    rng = np.random.default_rng(57)
    x = rng.normal(size=(24,6))
    y = rng.normal(scale=.02,size=(len(x),10))
    np.testing.assert_array_equal(model.read(x[0]),np.zeros(10))
    for row,value in zip(x,y,strict=True):
        model.add(row,value)
    gram = np.exp(-.5*((x[:,None]-x[None,:])**2).sum(2))
    expected = gram@np.linalg.solve(gram+.25*np.eye(len(x)),y)
    np.testing.assert_allclose([model.read(k) for k in x],expected,atol=1.e-10)
