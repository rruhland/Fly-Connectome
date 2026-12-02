import numpy as np
import pytest

pytest.importorskip('mujoco')

from scripts.experimental import tt308_point_entrance as study


def move(x, serial, shot):
    return np.array([x]), np.array([[x]]), ('live', serial, shot)


def test_fifo_bridge_preserves_whole_history_and_zero_write_game():
    initial=[move(i,28,1) for i in range(study.CAPACITY)]
    direct=[move(.1,31,1),move(.3,33,2),move(.5,33,3)]
    checked=study.bridge(initial,initial[3:]+direct,30,33,[1,0,2])
    assert [len(t) for t in checked]==[1,0,2]
    assert [r[2] for rows in checked for r in rows]==[r[2] for r in direct]


def test_fifo_bridge_rejects_same_measurements_with_wrong_credit_tag():
    initial=[move(i,28,1) for i in range(study.CAPACITY)]
    with pytest.raises(ValueError,match='uncredited'):
        study.bridge(initial,initial[1:]+[move(1,30,1)],30,31,[1])
    with pytest.raises(ValueError,match='overlapping'):
        study.bridge(initial,initial,30,31,[study.CAPACITY])


def test_exact_prefix_ignores_unexecuted_future_command_when_comparing():
    a=dict(actions=[[0.],[.3],[.4]])
    b=dict(actions=[[0.],[.1]])
    assert study.actual_change(a,b)==1
    assert study.actual_change(a,a) is None
