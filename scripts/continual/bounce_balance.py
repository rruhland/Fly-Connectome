"""Express blade attitude relative to the observed starting joint pose."""
import numpy as np

from .bounce_pan import align


class Level:
    """Assume a horizontal drop pose. Keep the learned translational model."""
    def __init__(self,arm,home):
        self.arm,self.sign = arm,arm.sign
        n = arm.pose(home)[0,3:]
        if not np.isfinite(n).all() or n[2]<=0:
            raise ValueError("Expected an upward facing blade")
        self.rotation = align(n/np.linalg.norm(n),np.array([0.,0.,1.]))

    def pose(self,q):
        poses = self.arm.pose(q).copy()
        poses[:,3:] = poses[:,3:]@self.rotation.T
        return poses

    def tangent(self,q):
        jac = self.arm.tangent(q).copy()
        jac[3:] = self.rotation@jac[3:]
        return jac
