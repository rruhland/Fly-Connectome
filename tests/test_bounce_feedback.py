import numpy as np
import pytest

from scripts.continual.bounce_feedback import Feedback


def test_learn_tracking_fraction_then_recover_one_bad_encoder():
    f = Feedback()
    q = np.zeros(5)
    f.observe(q,q)
    for i in range(40):
        command = q+np.deg2rad(.6)*(-1)**i
        q += .75*(command-q)
        np.testing.assert_array_equal(f.observe(q,command),q)
    assert f.gain[1] == pytest.approx(.75,abs=.02)
    bad = q.copy()
    bad[1] += np.deg2rad(3.)
    seen = f.observe(bad,q)
    np.testing.assert_allclose(seen,q)
    assert f.mask.tolist()==[False,True,False,False,False]
    assert f.replaced==1 and bad[1]!=seen[1]
    np.testing.assert_array_equal(f.observe(q,q),q)
    assert not f.mask.any()


def test_stalled_and_persistent_changes_are_not_hidden():
    f = Feedback()
    q = np.zeros(5)
    alt = np.full(5,np.deg2rad(3.))
    f.observe(q,q)
    for _ in range(5):
        np.testing.assert_array_equal(f.observe(q,alt),q)
    assert f.replaced==0
    np.testing.assert_allclose(f.observe(alt,q),q)
    np.testing.assert_array_equal(f.observe(alt,q),alt)
    assert not f.mask.any()
    with pytest.raises(ValueError):
        f.observe(np.full(5,np.nan),alt)
