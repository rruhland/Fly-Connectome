from types import SimpleNamespace

import numpy as np
import pytest

from scripts.experimental import tt477_rubber_mount as experiment


def test_angle_is_composed_on_the_physical_racket_and_restored_after_failure():
    mujoco = experiment.mujoco
    model = mujoco.MjModel.from_xml_string('''
        <mujoco><worldbody><body euler="10 0 0"><geom name="rival_racket"
        type="cylinder" size=".08 .005" euler="0 15 0"/></body></worldbody></mujoco>''')
    arena = SimpleNamespace(model=model, data=mujoco.MjData(model))
    geom = model.geom("rival_racket").id
    mujoco.mj_forward(model, arena.data)
    original_axis = arena.data.geom_xmat[geom].reshape(3, 3)[:, 2].copy()
    original_quat = model.geom_quat[geom].copy()
    original_flag = model.geom_sameframe[geom]
    with pytest.raises(RuntimeError, match="end trial"):
        with experiment.mount(arena, 1.2):
            axis = arena.data.geom_xmat[geom].reshape(3, 3)[:, 2]
            assert np.degrees(np.arccos(axis @ original_axis)) == pytest.approx(1.2)
            raise RuntimeError("end trial")
    assert np.array_equal(model.geom_quat[geom], original_quat)
    assert model.geom_sameframe[geom] == original_flag
    assert np.array_equal(arena.data.geom_xmat[geom].reshape(3, 3)[:, 2], original_axis)
