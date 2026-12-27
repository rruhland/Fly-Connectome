"""CL1923. Optical evidence about a physical change on completed trials."""
from dataclasses import dataclass
import numpy as np

from . import rebound_curve as prior

arc = prior.arc_balance.arc


def observe(detections):
    """Estimate the second coefficient, and cues that could bias that estimate."""
    f = arc.sight(detections)
    if not f:
        return
    t = prior.arc_balance.schedule([m.stamp/1000 for m in f])
    f = [prior.arc_balance.replace(m,stamp=1000*v) for m,v in zip(f,t,strict=True)]
    lows = arc.lows(f)
    if len(lows)<2:
        return
    hit = arc.arc(f,lows[1],lows[0],lows[2] if len(lows)>2 else np.inf)
    if not hit:
        return
    time = hit["time"]
    blade = arc.blade(f,time)
    ratio = arc.rebound(hit,blade)
    if not ratio:
        return
    points = [(m.stamp-time,m.face) for m in f if m.face is not None and abs(m.stamp-time)<90]
    a = 0.
    if len(points)>=4:
        x,y = np.array(points).T
        a = 2000*np.polynomial.polynomial.polyfit(x,y,2)[2]
    first = arc.arc(f,lows[0],-np.inf,lows[1])
    start = arc.blade(f,first["time"]) if first else None
    r = arc.rebound(first,start)
    # Missing first estimate means zero first-hit residual about the practice anchor.
    return [ratio,blade-hit["incident"],blade,a,r or .62,
            start-first["incident"] if r else 2.]


def train(pairs,dimensions):
    """Only the material grouping in prior practice labels the discriminant."""
    x = np.array([p for p in pairs if None not in p],float)[:,:,:dimensions]
    if x.shape[1]!=2 or len(x)<3 or not np.isfinite(x).all():
        raise ValueError("Need matched visible examples")
    center = x.mean((0,1))
    scale = np.maximum(x.std((0,1)),1.e-5)
    z = (x-center)/scale
    direction = (z[:,1]-z[:,0]).mean(0)
    err = (z-z.mean(0)).reshape(-1,dimensions)
    cov = err.T@err/len(err)+.12*np.eye(dimensions)
    w = np.linalg.solve(cov,direction)/scale
    return dict(center=center.tolist(),weights=w.tolist(),count=len(x))


def evidence(model,observation):
    if observation is None:
        return 0.
    w = np.asarray(model["weights"])
    x = np.asarray(observation[:len(w)])
    if x.shape!=w.shape or not np.isfinite(x).all():
        raise ValueError("Bad optical signature")
    return float(np.clip((x-model["center"])@w,-6.,6.))


@dataclass
class Filter:
    hazard: float = .20
    probability: float = .50

    def predict(self):
        return self.hazard+(1.-2.*self.hazard)*self.probability

    def update(self,log_evidence):
        p = self.predict()
        self.probability = float(p/(p+(1.-p)*np.exp(-log_evidence)))
        return self.probability
