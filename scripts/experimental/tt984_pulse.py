"""Let the probe override automatic recovery while the arm is calibrating."""
import sys
import numpy as np
from unittest.mock import patch
from . import tt984_actuator_play as T

Original = T.K.policy.OnlinePlayer


class Calibrating(Original):
    def begin_point(self):
        super().begin_point()
        self.remaining = T.L.TICKS

    def step(self,optical,q,reference):
        u = super().step(optical,q,reference)
        if self.remaining:
            assert self.move is None and not self.waiting
            self.remaining -= 1
            return np.zeros_like(u)
        return u


if __name__=='__main__':
    with patch.object(T.K.policy,'OnlinePlayer',Calibrating):
        T.run(int(sys.argv[1]))
