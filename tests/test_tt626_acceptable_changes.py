import numpy as np

from scripts.experimental import tt626_acceptable_changes as T
from scripts.experimental.tt4_transfer_trial import _read


def test_reference_effect_has_matched_signs_and_no_gripper_change():
    x = T.changes()
    assert x.shape==(33,5)
    np.testing.assert_allclose(x[1:17],-x[17:])
    np.testing.assert_allclose(np.linalg.norm(x[1:],axis=1),T.RADIUS)
    u = np.zeros((8,6))
    u[:,5] = -.1
    rails = np.ones(6)
    a = T.templates(np.zeros(6),u,rails,-rails,rails)
    assert a.shape==(97,21,6)
    np.testing.assert_allclose(a[33,:5,0],[.48,.96,1.,1.,1.])
    np.testing.assert_allclose(a[49,:5,0],[-.48,-.96,-1.,-1.,-1.])
    np.testing.assert_allclose(a[:,:,5],np.tile(a[0,:,5],(97,1)))


def test_distinct_held_approaches_and_independent_original_games():
    p = _read(T.PLAN)
    train = [c for g in p["groups"] for c in g]
    held = p["held"]
    for key in ("id","parent","arrival"):
        assert not {c[key] for c in train}&{c[key] for c in held}
    assert len({c["parent"] for c in held})==len({c["arrival"] for c in held})==16
    assert len({c["id"] for c in held})==15
