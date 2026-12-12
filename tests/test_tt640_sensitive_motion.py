import numpy as np
from scripts.experimental import tt640_sensitive_motion as T, tt640_report as fit
from scripts.experimental.tt4_transfer_trial import _read


def test_for_identity_metric_same_as_original_local_fit():
    rng = np.random.default_rng(4)
    x = rng.normal(size=(110,21))
    y = rng.normal(size=(110,10,5))
    q = rng.normal(size=21)
    model = T.J.Prior(x,y)
    d,i = model.tree.query(q,k=80)
    value = fit.local(x[i],y[i],np.tile(np.eye(5),(80,1,1)),q,d)
    np.testing.assert_allclose(value.ravel(),model.predict(q),atol=1e-10)


def test_physical_metric_has_positive_floor_and_recognizes_shared_effects():
    velocity = np.zeros((11,3))
    velocity[[1,3],0] = .35
    velocity[[2,4],0] = -.35
    mask = np.ones(11,dtype=bool)
    mask[6] = False
    velocity[6] = np.nan
    h = T.metric(velocity,mask)
    np.testing.assert_allclose(h[:2,:2],[[2,1],[1,2]])
    assert np.linalg.eigvalsh(h).min()>=1.-1.e-10
    assert h[2,2]==4.


def test_interventions_share_exact_teacher_suffix_and_gripper():
    p = np.random.default_rng(7).random((21,6))
    y = T.perturb(p)
    np.testing.assert_array_equal(y[0],p)
    np.testing.assert_array_equal(y[:,T.N:],np.broadcast_to(p[T.N:],y[:,T.N:].shape))
    np.testing.assert_array_equal(y[:,:,5],np.broadcast_to(p[:,5],y[:,:,5].shape))
    np.testing.assert_allclose(y[1::2]+y[2::2],np.broadcast_to(2*p,y[1::2].shape))


def test_archive_model_uses_same_treatment_labels_as_native_results():
    native = _read(T.fast.archive.ROOT/"summary.json")
    nominal = _read(T.fast.ROOT/"summary.json")
    assert len(native["rows"])==len(nominal["rows"])==62
    for a,b in zip(native["rows"],nominal["rows"],strict=True):
        assert (a["game"],a["leg"],a["after10"])==(b["game"],b["leg"],b["paid"])
