"""CL1453. Learn vertical velocity sensitivity from applied joint receipts."""
import numpy as np

from . import arm_profile as arm
from .opening_replay import LEVER

STEP = 360/4096
ORDER = ('table','between','within','combined')


def deadline(e,now):
    if not e or e['n'] not in (1,2) or not e['request']:
        return None
    h = 30*(e['request']['time']-.5-now)
    return (e['n']+1,h) if 2<=h<=4.5 else None


def response(w,h,release=False):
    """mm/s effect of one extra count on all three joints, single 30 Hz bin."""
    if not np.isfinite(h) or not 1<=h<8:
        raise ValueError('Unsupported lead')
    k = int(h)
    coeff = np.asarray(w).reshape(3,8)
    v = coeff[:,k]
    if release:
        v = v-coeff[:,k-1]
    return float(30*STEP*(LEVER@v))


class History:
    def __init__(self):
        self.initial = arm.Profile().model
        self.shared = arm.Profile().model

    def begin(self):
        self.short = arm.Profile().model
        self.between = self.shared.w.copy()
        self.taps = np.zeros((3,8))
        self.sent = np.zeros(3)
        self.last = None

    def observe(self,q):
        if self.last is not None and self.taps.any():
            for model in (self.short,self.shared):
                model.update(self.taps,np.subtract(q,self.last))
        self.last = np.array(q)

    def effect(self,h,release=False):
        return [response(w,h,release) for w in (self.initial.w,self.between,self.short.w,self.shared.w)]

    def accept(self,u):
        self.taps[:,1:] = self.taps[:,:-1].copy()
        self.taps[:,0] = u-self.sent
        self.sent = np.array(u)
