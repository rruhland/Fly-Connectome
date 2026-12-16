"""CL317. Incremental correction of the requested normal launch speed."""
import numpy as np
from . import visible_returns as base

ROLES = ('online','first','frozen')
CAP = 240


class Feedback:
    def __init__(self,role):
        self.role = role
        self.peak = None
        self.bias = 0.
        self.events = []

    def observe(self,tick,x,plane):
        if x is None:
            return
        if x[5]>0:
            self.peak = x[2] if self.peak is None else max(self.peak,x[2])
        elif self.peak is not None:
            height = max(0.,self.peak-plane)
            error = np.sqrt(19.62*base.RISE)-np.sqrt(19.62*height)
            if self.role=='online' or (self.role=='first' and not self.events):
                self.bias = float(np.clip(self.bias+.5*error,-.6,.6))
            self.events.append([tick,float(height),self.bias])
            self.peak = None


class Player(base.Player):
    def __init__(self,arm,limits,role,factor,offset):
        super().__init__(arm,limits,'steer',factor,offset)
        self.feedback = Feedback(role)

    def effect(self,at,incoming):
        aim,rate = super().effect(at,incoming)
        if not self.feedback.bias:
            return aim,rate
        vz = np.sqrt(19.62*base.RISE)
        desired = np.r_[(self.center[:2]-at)*(4.905/vz),vz]-incoming
        axis = (desired/np.linalg.norm(desired))@self.jac[:3]
        adjustment = self.feedback.bias/self.factor
        return aim,rate+axis*adjustment/(60*(axis@axis+1.e-8))

    def step(self,x,q,ref):
        if self.tick:
            self.feedback.observe(self.tick,x,self.center[2]+.026)
        return super().step(x,q,ref)
