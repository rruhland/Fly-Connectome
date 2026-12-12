"""Look past the gripper while waiting for an incoming wrist-only track."""
import numpy as np

from . import so101_online, so101_shared_camera

ROLL = .18


class ReadyRoll(so101_online.OnlinePlayer):
    """Apply one change to the waiting posture. Keep the original active stroke."""

    def begin_point(self):
        super().begin_point()
        self.home_roll = None

    def step(self, optical, q, reference):
        if self.home_roll is None:
            self.home_roll = float(reference[4])
        u = super().step(optical, q, reference)
        if self.move is None and not self.waiting:
            stride, low, high = self.motor.limits
            target = np.clip(self.home_roll + ROLL, low[4], high[4])
            u[4] = np.clip((target - reference[4])/stride[4], -.8, .8)
        return u


class CameraPlayer(so101_shared_camera.CameraPlayer):
    """Same wrist-only and bounce API as TT1170 with an alternate ready posture."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.left is None:
            self.table = ReadyRoll(self.table.checkpoint())
