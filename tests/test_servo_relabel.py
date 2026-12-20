from types import SimpleNamespace
import numpy as np
from scripts.continual import servo_relabel as job,paired_dynamics as pairs


def test_interpolating_lag_preserves_the_physical_request():
    rng = np.random.default_rng(681)
    code = rng.normal(size=(8,4,5))
    delta = rng.normal(size=(8,5))
    other = job.remap(code,delta)
    np.testing.assert_allclose(other[:,0]+other[:,1],code[:,0]+code[:,1])
    np.testing.assert_array_equal(other[:,2:],code[:,2:])
    np.testing.assert_allclose(job.remap(other,-delta),code)


def test_weaken_does_not_change_damping_or_other_axes():
    a = np.arange(1.,8.)
    m = SimpleNamespace(actuator_gainprm=a[:,None].copy(),actuator_biasprm=np.stack((a,-a,-.17*a),axis=1))
    pairs.weaken(SimpleNamespace(model=m,axes=[1,2,3,4,5,6]),.75)
    np.testing.assert_array_equal(m.actuator_gainprm[:,0],a*[1.,.75,.75,.75,.75,.75,1.])
    np.testing.assert_array_equal(m.actuator_biasprm[:,2],-.17*a)
