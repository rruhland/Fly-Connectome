"""CL1751. Generate one early teaching example from each previous long track."""
from pathlib import Path

import numpy as np

from . import packet_calibration as cal, packet_revision as revise
from .packet_duel import credit, errors

ROOT = Path('artifacts/cl1751_track_age')
LOCK = '237341e3418c07ee8043a76f1a86e8b6574fc59fe026366f4abc8c6c056b83ca'
K = cal.K


def window(camera, length, initial, gain):
    """Read through four ticks after the cue. Return a pair and label clock shift."""
    earlier = max(0, length-K)
    if length < 1 or len(camera) < K+1+earlier:
        return None,earlier
    track = camera[-(K+1+earlier):][:K+1]
    if earlier:
        x = cal.replacement(track[0])
        if x is None:
            return None,earlier
        initial = x[0].copy()
        initial[2] -= K/60
    try:
        delta,weight = revise.change(track[0], track[-1])
    except ValueError:
        return None,earlier
    change = gain*(weight*delta)
    rolling = initial+change if initial[2]+change[2]>0 else initial
    middle = []
    for t,x in enumerate(track[1:],1):
        replacement = cal.replacement(x)
        if replacement is None:
            if t==K:
                return None,earlier
            continue
        f = replacement[0]
        f[2] += (t-K)/60
        if t<K:
            middle.append(f[:3])
        else:
            raw = f
    if not middle:
        return None,earlier
    center = np.median(middle,axis=0)
    a,b = rolling[:3],raw[:3]
    scale = cal.SCALE[:3]
    d = (b-a)/scale
    vote = (abs(a-center)-abs(b-center))/scale
    key = np.r_[1.,d,abs(d),vote,np.ptp(middle,axis=0)/scale,min(length,K)/12.]
    return (rolling,raw,np.clip(key,-4.,4.)),earlier


def shifted(label, earlier):
    answer = np.array(label,dtype=float)
    answer[2] += earlier/60
    return answer


class Competition:
    def __init__(self):
        self.gram = 9*np.eye(14)
        self.cross = np.zeros(14)
        self.samples = []

    def predict(self,pair,rotate=False):
        x = pair[2]
        direction = np.linalg.solve(self.gram,x)
        cross = self.cross
        if rotate and self.samples:
            keys,target = map(np.asarray,zip(*self.samples))
            cross = keys.T@np.roll(target,len(keys)//2)
        score = float(direction@cross)
        cost = float(np.sqrt(x@direction))
        return dict(n=len(self.samples), forecast=score, cost=cost, use=score>cost)

    def add(self,pair,label):
        x,y = pair[2],credit(pair,label)
        self.gram += np.outer(x,x)
        self.cross += x*y
        self.samples.append((x,y))
