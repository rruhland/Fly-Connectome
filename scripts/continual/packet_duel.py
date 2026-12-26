"""CL1576. Select between complete strokes on a public optical comparison."""
from pathlib import Path

import numpy as np

from . import packet_calibration as cal

ROOT = Path('artifacts/cl1576_packet_duel')
LOCK = 'bf8d14f669f48ddcf8e9fc76d94b5dce9602e9706e0de706de35e2a397bc633e'
S = cal.SCALE[:3]


def evidence(initial,track,length):
    assert len(track)==5 and length>4
    forecasts = []
    for j,x in enumerate(track[1:],1):
        obs = cal.replacement(x)
        if obs is None:
            if j==4:
                return None
            continue
        f = obs[0]
        f[2] += (j-4)/60.
        forecasts.append(f)
    if len(forecasts)<2:
        return None
    latest = forecasts[-1]
    middle = np.asarray(forecasts[:-1])[:,:3]
    center = np.median(middle,axis=0)
    a,b = initial[:3],latest[:3]
    d = (b-a)/S
    vote = (abs(a-center)-abs(b-center))/S
    key = np.r_[1.,d,abs(d),vote,np.ptp(middle,axis=0)/S,length/12.]
    return initial,latest,np.clip(key,-4.,4.),float(vote.mean())


def errors(pair,label):
    return abs((np.stack(pair[:2])[:,:3]-np.asarray(label)[:3])/S).mean(1)


def credit(pair,label):
    a,b = errors(pair,label)
    return float(np.clip(a-b,-2.,2.))


class Judge:
    def __init__(self):
        self.gram = 9.*np.eye(14)
        self.cross = np.zeros(14)
        self.n = 0

    def read(self,pair):
        return float(pair[2]@np.linalg.solve(self.gram,self.cross))

    def write(self,pair,label):
        if pair is None or label is None:
            return
        x = pair[2]
        self.gram += np.outer(x,x)
        self.cross += x*credit(pair,label)
        self.n += 1
