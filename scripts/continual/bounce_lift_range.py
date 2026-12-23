"""Estimate how far each pitch axis can lift from the loaded drop pose."""
import numpy as np

from .bounce_pitch import PITCH


class FixedRange:
    """Keep full lift. Allow a small backswing beyond the drop position."""
    def observe(self,q):
        return np.deg2rad(.6)


class LiftRange:
    """Allow downward follow-through in proportion to demonstrated lift.

    The SO-101 desk pose uses three parallel pitch axes. A positive
    increment lowers the paddle locally. No targets are generated here.
    """
    def __init__(self):
        self.origin = None
        self.previous = np.zeros(3)
        self.travel = np.zeros(3)

    def observe(self,q):
        if self.origin is None:
            self.origin = q[PITCH].copy()
        # Require two consecutive samples. Do not count a single encoder
        # spike or a constant deflection from the commanded starting pose.
        lift = self.origin-q[PITCH]
        self.travel = np.maximum(self.travel,np.minimum(lift,self.previous))
        self.previous = lift
        return np.clip(.35*(self.travel-np.deg2rad(.25)),0.,np.deg2rad(1.5))


def follow_through(action,offset,stride,room):
    """Only reduce positive increments. Never reverse a proposal or add motion."""
    out = action.copy()
    remaining = np.maximum(0.,room-offset[PITCH])
    out[PITCH] = np.minimum(out[PITCH],remaining/stride[PITCH])
    return out
