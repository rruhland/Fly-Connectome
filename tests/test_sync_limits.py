import numpy as np
from scripts.continual import sync_limits as play


def test_clipped_motion_and_release():
    limits = np.broadcast_to(np.array([[.08],[-2.],[2.]]),(3,5))
    start = np.array([-2.,2.,0.,0.,0.])
    u = np.tile([-.7,.7,0.,0.,0.],(46,1))
    u[10:] *= -1.
    for age in (0,3,6):
        motor = play.Movement(u,30.,limits)
        ref = start.copy()
        sent = []
        for _ in u:
            cmd = motor.step(ref,age)
            sent.append(cmd)
            ref = np.clip(ref+cmd*limits[0],limits[1],limits[2])
        expected = play.skill.interface.quantize(start,limits,play.skill.timing.repay(u,30.,age))
        np.testing.assert_array_equal(sent,expected)
