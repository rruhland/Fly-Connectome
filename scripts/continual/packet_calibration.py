"""CL1561. Fit the replacement camera observation independently from the initial cue."""
from pathlib import Path

import numpy as np

from . import arrival_clock as cam

ROOT = Path('artifacts/cl1561_packet_calibration')
LOCK = '12f87b75b19c1cb189bedf8bac8bb2a5db474ab756a1459812e52be9c2d0d955'
ROLES = ('rolling','unit','initial','raw','fixed','online','cold','rotated','omit','rolling_omit')
K = 4
SCALE = np.array([.03,.03,.01,.15,.15,.25])


def replacement(x):
    if x is None or x[4]>=-.85 or x[1]<=cam.PLANE or x[2]<=.78:
        return None
    try:
        f,key = cam.features(x)
    except ValueError:
        return None
    if key[-1]<=0:
        return None
    f[2] += K/60.
    return f,key


class Calibration:
    """Sufficient statistics for six ridge fits, in packet coordinates."""
    def __init__(self):
        self.gram = np.eye(14)*9.
        self.cross = np.zeros((14,6))
        self.n = 0

    def predict(self, sample):
        raw,key = sample
        shift = key@np.linalg.solve(self.gram,self.cross)
        return raw+SCALE*np.clip(shift,-2.,2.)

    def add(self, sample, label, sign=1):
        if sample is None or label is None:
            return
        raw,key = sample
        residual = (np.asarray(label)-raw)/SCALE
        self.gram += sign*np.outer(key,key)
        self.cross += sign*np.outer(key,residual)
        self.n += sign


def reconcile(initial, later):
    revised = later.copy()
    revised[K:2*K] += (later[:K]-initial[:K]).mean(0)
    revised[:K] = initial[:K]
    return np.clip(revised,-.8,.8)
