"""Vision 05. When does smoothing camera read timestamps help?"""
from collections import deque
import json
from pathlib import Path

import numpy as np

from .cameras import Track

ROOT = Path("artifacts/real_bouncing/vision05")


class Pace:
    """Fit a local affine clock over the last 24 received frame times."""
    def __init__(self):
        self.times = deque(maxlen=24)
        self.last = None

    def read(self, t):
        if self.times and not .025 < t-self.times[-1] < .075:
            self.times.clear()
        self.times.append(t)
        value = t
        if len(self.times)>=5:
            times = np.array(self.times)
            x = np.arange(len(times))-(len(times)-1)/2
            value = times.mean()+x[-1]*((times-times.mean())@x)/(x@x)
        self.last = float(value)
        return self.last


def sequence(seed,period,variable,n=100,switch=False):
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-np.pi,np.pi)
    up = np.array([np.cos(angle),np.sin(angle)])
    scale = rng.uniform(500,1350)
    radius = .02*scale
    phase = rng.uniform(0,.05)
    sigma = rng.uniform(.4,1.6)
    for i in range(n):
        nominal = i*.05+phase
        received = nominal+rng.uniform(0,.016)
        capture = received if variable != (switch and i>=n//2) else nominal
        phase_time = capture%period
        z = 4.905*phase_time*(period-phase_time)
        xy = np.array([320,240])+scale*up*z+rng.normal(0,sigma,2)
        ball = (*xy,radius+rng.normal(0,.35))
        if rng.random()<.05:
            ball = None
        yield capture,received,ball,z


def evaluate(seed,period,variable):
    tracks = [Track(),Track()]
    pace = Pace()
    heights,predictions = [],[]
    coverage = np.zeros(2,dtype=int)
    hits = [[],[]]
    start = None
    for t,received,ball,z in sequence(seed,period,variable):
        if start is None:
            start = t
        errors,offsets = [],[]
        for k,stamp in enumerate((received,pace.read(received))):
            track = tracks[k]
            view = track.view
            prior = view.predict(stamp)
            count = view.contacts
            value = track.sample(stamp,ball)
            if track.view is view and view.contacts>count:
                hits[k].append(view.last_hit)
            if ball is not None and prior is not None:
                offsets.append(float(np.linalg.norm(prior-ball[:2])))
            if value["state"] is not None:
                coverage[k] += 1
                errors.append(1000*abs(value["state"][0]-z))
        if len(errors)==2:
            heights.append(errors)
        if len(offsets)==2:
            predictions.append(offsets)
    true = np.arange(period,t,period)
    counts = []
    for times in hits:
        left = set(true[true>start])
        for estimated in times:
            if left:
                nearest = min(left,key=lambda x:abs(estimated-x))
                if abs(nearest-estimated)<.05:
                    left.remove(nearest)
        matched = len(true)-len(left)
        counts.append([matched,len(left),len(times)-matched])
    return heights,predictions,coverage,counts


def report():
    results = {}
    for variable in (False,True):
        rows = [evaluate(seed+1000*index,period,variable)
                for index,period in enumerate([.20,.24,.28,.32,.36,.40])
                for seed in range(40)]
        def metrics(i):
            a = np.array([pair for r in rows for pair in r[i]])
            return dict(n=len(a),mae=a.mean(axis=0).tolist(),p90=np.percentile(a,90,axis=0).tolist())
        results["variable_capture" if variable else "regular_capture"] = dict(
            trajectories=len(rows),frames=100*len(rows),height_mm=metrics(0),next_px=metrics(1),
            estimates=np.sum([r[2] for r in rows],axis=0).tolist(),
            matched_missed_spurious=np.sum([r[3] for r in rows],axis=0).tolist())
    return results


if __name__=="__main__":
    result = report()
    print(result)
    (ROOT/"results.json").write_bytes((json.dumps(result,indent=2,allow_nan=False)+"\n").encode())
