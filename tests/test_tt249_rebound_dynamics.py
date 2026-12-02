import numpy as np
import pytest

pytest.importorskip('mujoco')

from scripts.experimental import tt249_dynamics_scaffold as scaffold
from scripts.experimental import tt249_rebound_dynamics as audit


def test_physical_plane_crossing_is_between_adjacent_native_knots():
    initial = np.array([0., .00, -1.40, 1.02, 0., -4., 1., 10., 0., 0.])
    path = np.array([[.01, .02, -1.44, 1.03, .2, -4., .9, 8., 0., 0.],
                     [.02, .04, -1.48, 1.04, .2, -4., .8, 6., 0., 0.]])
    got = audit.crossing(path, initial, -1.42)
    np.testing.assert_allclose(got, (initial+path[0])/2.)
    assert audit.crossing(path, initial, -1.50) is None
    assert audit.crossing(path, initial, -1.38) is None


def test_phase_target_cannot_override_original_bounce_or_release_preferences():
    target = np.array([.10,-.55,4.,.1])
    close=dict(bounce=np.array([.10,-.55,.76]), x=.12, z=scaffold.GOAL[0], vz=scaffold.GOAL[1])
    distant=dict(close,bounce=np.array([.10,-.63,.76]))
    assert scaffold.objective(close,target,receiver=True)==0.
    assert scaffold.objective(dict(close,z=1.05),target,receiver=True)>0.
    assert scaffold.objective(dict(close,z=1.05),target,receiver=False)==0.
    assert np.isinf(scaffold.objective(distant,target,receiver=True))
    assert np.isinf(scaffold.objective(dict(close,x=.51),target,receiver=True))


def test_composable_teacher_never_replaces_the_full_table_profile():
    module = scaffold.bench.full
    card = {'seed':231, 'reply_seed':917}
    original = module.FullTablePartner
    x=module.draw(card,1)
    with scaffold.teacher():
        assert issubclass(module.FullTablePartner, original)
        np.testing.assert_array_equal(x,module.draw(card,1))
    assert module.FullTablePartner is original
