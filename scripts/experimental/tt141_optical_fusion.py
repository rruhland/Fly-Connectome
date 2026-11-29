"""One-clock component fusion for the independent optical forward model."""

from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

FIXED = np.array([1., 1., 0.])
LABEL_DELAY = 4/60


@dataclass(frozen=True)
class Current:
    time: float
    pv: np.ndarray
    bounced: bool

    def advance(self, now):
        if not abs(now - self.time) <= 1.e-8:
            raise ValueError('A synchronized model input is not a future estimate')
        return self.pv[:3].copy(), self.pv[3:].copy()

    @property
    def velocity(self):
        return self.pv[3:]


class Tracker:
    def __init__(self, current, rotation):
        self.latest = current
        self.filter = self
        self._rotation = rotation

    def rotation(self, now):
        if not abs(now - self.latest.time) <= 1.e-8:
            raise ValueError('Angular readout uses the synchronized forward clock')
        return self._rotation(now) if callable(self._rotation) else np.zeros(3)


def compatibility(old, dense):
    """Keep a possibly ambiguous impact from combining opposite flight phases."""
    if old is None or dense is None:
        return 'missing'
    a, b = np.asarray(old), np.asarray(dense)
    if not (a.shape == b.shape == (6,) and np.isfinite(a).all() and np.isfinite(b).all()):
        return 'invalid'
    if max(a[4], b[4]) >= -.9:
        return 'not_inbound'
    if abs(a[1]-b[1]) > .10 or abs(a[2]-b[2]) > .035:
        return 'position_disagrees'
    # A falling ball within 38 mm of the surface or a descent/rise
    # disagreement near the table may be passing through a still-unseen bounce.
    if min(a[2], b[2]) < .815 and min(a[5], b[5]) < .55:
        return 'near_unsettled_table'
    if min(a[2], b[2]) < .87 and min(a[5], b[5]) < -.18 and max(a[5], b[5]) > .18:
        return 'rebound_disagrees'
    return 'joint_inbound'


def combine(old, dense, weights=FIXED):
    """Use the same convex weight for position and velocity on each axis."""
    a, b = np.asarray(old), np.asarray(dense)
    w = np.tile(np.asarray(weights), 2)
    if w.shape != (6,) or not ((w>=0)&(w<=1)).all():
        raise ValueError('The three axis weights must be convex')
    return a + w*(b-a)


def original_at(legacy, now):
    f = legacy.latest
    if f is None or not 0 <= now-f.time < .105 or f.rms >= 2.4 or f.depth_sigma >= .16:
        return None
    return np.r_[*f.advance(now)]


class DelayedCovariance:
    """Learn component weights from prediction errors on later delivered RGB only.

    The same causal ballistic extrapolator is applied to each input. It is a
    small tracker reliability estimator, not a native collision model. A vote
    at tick t may only change weights after a valid later image arrives.
    """
    def __init__(self):
        self.pending = deque()
        self.n = 0
        self.sum = np.zeros((3, 3))  # old^2, dense^2, old*dense
        self.mass = 0.
        self.last_image = -1.
        self.prior_valid = None

    @property
    def weights(self):
        if self.n < 6:
            return FIXED.copy()
        a, b, c = self.sum/max(self.mass,1.)
        separation = np.maximum(0.,a+b-2*c)
        # Shared camera noise contributes similarly to a,b,c and cancels.
        # A floor and shrinkage to the fixed prior suppress unstable ratios.
        floor = .0015**2
        estimate = np.clip((a-c+floor*FIXED)/(separation+floor), 0., 1.)
        alpha = min(.85,self.n/(self.n+12))
        return FIXED + alpha*(estimate-FIXED)

    def plan(self, now, old, dense):
        if not (np.isfinite(old).all() and np.isfinite(dense).all()):
            raise ValueError('Invalid public prediction')
        states=np.stack([old,dense]); h=LABEL_DELAY
        predicted = states[:,:3] + h*states[:,3:] + .5*h*h*np.array([0.,0.,-9.81])
        # Extrapolate only on a coherent side of a possible bounce.
        if min(states[:,2].min(),predicted[:,2].min()) < .830:
            return
        self.pending.append((now+h,predicted,states[:,1].mean()))

    def ingest(self, when, point, *, delivered_by):
        if when>delivered_by+1.e-7:
            raise ValueError('Future image supplied before its delivery')
        if when<=self.last_image+1.e-8:
            return
        self.last_image=when
        q=None if point is None else np.asarray(point)
        if q is not None and np.isfinite(q).all():
            # Do not score a free-flight prediction across an observed table
            # approach, reversal, or gap spanning the complete shot segment.
            if q[2]<.830 or (self.prior_valid is not None and
                    (when-self.prior_valid[0]>.026 or q[1]>self.prior_valid[1]+.007)):
                self.pending.clear()
            self.prior_valid = when,float(q[1])
        while self.pending and self.pending[0][0]<=when+1.e-7:
            stamp,estimate,initial_y=self.pending.popleft()
            if (abs(when-stamp)>.0042 or q is None or not np.isfinite(q).all() or
                    q[2]<.830 or not -.75<q[1]-initial_y<-.055):
                continue
            a,b=np.clip(estimate-q,-.06,.06)
            self.sum=.94*self.sum+np.stack([a*a,b*b,a*b])
            self.mass=.94*self.mass+1.
            self.n+=1


@contextmanager
def attach(model, session, *, adaptive=False):
    """Only substitute the tracker passed into the ordinary engine.observe."""
    begin, observe = model.begin, model.engine.observe
    notes=[]; stats=dict(decisions=notes)
    learner = None
    seen = 0

    def start():
        nonlocal learner, seen
        begin(); session.begin()
        notes.clear(); learner=DelayedCovariance() if adaptive else None; seen=0

    def update(tick, legacy, q, reference):
        nonlocal seen
        now=tick*model.engine.twin.control_dt
        result=session.fit(now)
        old=original_at(legacy,now)
        dense=None if result is None else np.asarray(result[0][0])
        if result is not None and result[1].time > now+1.e-8:
            raise ValueError('Dense fit parameterized after the shared decision clock')
        # A dense arc can be parameterized at an earlier bounce. The returned
        # p/v has already been evaluated at now by the host's causal fit().
        tag=compatibility(old,dense)
        if learner is not None:
            while seen < len(session.points) and session.points[seen]['time'] <= now+1.e-8:
                point=session.points[seen]; seen+=1
                learner.ingest(point['time'],point['point'],delivered_by=now)
        weights=FIXED if learner is None else learner.weights
        merged=combine(old,dense,weights) if tag=='joint_inbound' else None
        kind='legacy' if merged is None else 'fused'
        notes.append(dict(tick=tick,source=kind,gate=tag,
                          mixed_pv=None if merged is None else merged.tolist(),
                          legacy_time=None if legacy.latest is None else float(legacy.latest.time),
                          legacy_bounced=None if legacy.latest is None else bool(legacy.latest.bounced),
                          dense_fit_time=None if result is None else float(result[1].time),
                          weights=weights.tolist(),updates=0 if learner is None else learner.n))
        if merged is None:
            return observe(tick,legacy,q,reference)
        if learner is not None:
            learner.plan(now,old,dense)
        legacy_rotation=getattr(getattr(legacy,'filter',None),'rotation',None)
        latest=Current(float(now),merged,bool(legacy.latest.bounced))
        return observe(tick,Tracker(latest,legacy_rotation),q,reference)

    with patch.object(model,'begin',start), patch.object(model.engine,'observe',update):
        yield stats
