"""Causal, offline optical estimates from public desk marks. Standard library only.

One Observer per held scene. Pass only Observation or its time, blade and frames.
No device, policy, checkpoint, setup label, command, phase clock or outcome.
Optical cues cannot establish contact, release from fingers or authority to move.
"""
from collections import deque
from dataclasses import dataclass
from math import isfinite
from statistics import median

RADIUS = .020
CONTACT = .026
G = 9.81
Pair = tuple[float, float]


@dataclass(frozen=True, slots=True)
class Estimate:
    """Face-relative image estimates in metres and seconds.

    offset and velocity are (right, up) at the most recent accepted exposure.
    stamp is that camera's host timestamp. age includes the assumed camera lag.
    projected is a short estimate at feedback time, absent through a possible
    crossing. sigma is a heuristic position error scale, not a fitted interval.
    engage and rebound are single-read optical cues, confirmed remembers onset.
    candidate denotes an earlier, less selective side-only descent test.
    """
    time: float
    stamp: float | None
    age: float | None
    offset: Pair | None
    velocity: Pair | None
    projected: Pair | None
    sigma: float | None
    engage: bool
    rebound: bool
    crossing: bool
    reason: str
    confirmed: bool
    candidate: bool


@dataclass(frozen=True, slots=True)
class _Mark:
    t: float
    x: float
    y: float
    ratio: float
    # Absolute displacement of the ball in registered image coordinates.
    right: float | None = None
    up: float | None = None
    ball_y: float | None = None


def _slope(a, b):
    return (b.y-a.y)/(b.t-a.t)


def _descent(a, b):
    """Sensitive single-view diagnostic. Can be triggered by a hand."""
    return (.012 <= b.t-a.t <= .085 and .075 < b.y < .38 and abs(b.x) < .055
            and a.y-b.y >= .009 and _slope(a, b) <= -.22 and b.ratio < 1.45)


class _Track:
    """Timed face-relative measurements, with optional absolute motion checks."""
    def __init__(self):
        self.points = deque(maxlen=8)

    def push(self, m):
        """Return accepted, single-view descent, and newly observed near-face turn."""
        pts = self.points
        if not (.63 <= m.ratio <= 1.75 and abs(m.x) < .13 and -.065 < m.y < .45):
            return False, False, False
        if pts and m.t-pts[-1].t > .105:
            pts.clear()
        if not pts:
            if m.ratio >= 1.45:
                return False, False, False
            pts.append(m)
            return True, False, False
        a = pts[-1]
        dt = m.t-a.t
        if not .009 <= dt <= .105 or abs(m.y-a.y) > .009+3.5*dt:
            return False, False, False
        # A lateral jump during a fast descent is ambiguous. Reject it even
        # when its apparent radius would independently be acceptable.
        if abs(m.x-a.x) > .008+.65*dt:
            return False, False, False
        if len(pts) >= 2 and dt <= .07:
            z = pts[-2]
            predicted = a.x+dt*(a.x-z.x)/(a.t-z.t)
            if abs(m.x-predicted) > .010+.28*dt:
                return False, False, False
        if m.ratio >= 1.45:
            # Retain an enlarged streak only along an existing downward
            # trajectory, close to the same image bearing. No new lock.
            if (len(pts) < 2 or _slope(pts[-2], a) >= -.16
                    or m.y-a.y >= -.006 or abs(m.x-a.x) > .009+.24*dt):
                return False, False, False
        turn = False
        if (len(pts) >= 2 and .006 <= a.y <= .072 and m.y-a.y > .010
                and abs(a.x) < .075 and abs(m.x) < .085 and dt <= .077
                and .14 < _slope(a, m) < 2.8 and m.ratio < 1.45):
            # At least one prior approach. A short flattened trough can
            # precede the first rising sample. A declining face alone cannot
            # turn a stationary image of the ball into an absolute rise.
            approach = any(0 < a.t-p.t <= .11 and p.y-a.y >= .013 and _slope(p, a) < -.20
                           for p in list(pts)[-4:-1])
            turn = (approach and a.y <= pts[-2].y+.006
                    and (a.up is None or m.up-a.up > .006))
        pts.append(m)
        return True, _descent(a, m), turn

    def velocity(self):
        if len(self.points) < 2:
            return None
        a, b = self.points[-2], self.points[-1]
        dt = b.t-a.t
        vx, vy = (b.x-a.x)/dt, _slope(a, b)
        # A secant measures the midpoint speed. Use gravity to move it to
        # the later endpoint only on continuous motion, never across a turn.
        if len(self.points) >= 3:
            old = _slope(self.points[-3], a)
            if old*vy > 0 and abs(vy) > .055:
                vy -= .5*G*dt
        return vx, vy


@dataclass(frozen=True, slots=True)
class _Rest:
    t: float
    x: float
    y: float
    radius: float
    wrist: tuple[float, float, float]
    wrist_stamp: float


def _finite(v):
    return all(isfinite(x) for x in v)


class Observer:
    """Optical development observer. Start afresh at each change of setup.

    image_age is the assumed exposure-midpoint-to-host interval in seconds.
    It is never inferred from the attempt outcome or future measurements.
    """
    def __init__(self, image_age=.040):
        if not 0 <= image_age <= .150:
            raise ValueError("Invalid camera age assumption")
        self.image_age = image_age
        self._time = self._stamp = self._wrist = -float("inf")
        self._track = _Track()
        self._held = deque(maxlen=6)
        self._rest = None
        self._confirmed = False

    def _acquire(self, f, blade):
        if self._confirmed or f.wrist is None or f.wrist_stamp <= self._wrist or f.wrist_repeated:
            return
        x, y, radius = f.ball
        fx, fy = f.face
        w = f.wrist
        if not (.18*blade[2] < radius < .34*blade[2] and 7 < w[2] < 70
                and abs(x-fx) < .75*blade[2] and .095 < (fy-y)*RADIUS/radius < .37
                and abs(fy-blade[1]) < .12*blade[2] and abs(f.wrist_stamp-f.stamp) <= .05):
            return
        held = self._held
        if held:
            old = held[0]
            if (f.stamp-held[-1].t > .105 or abs(x-old.x) > .22*old.radius
                    or abs(y-old.y) > .17*old.radius or abs(w[1]-old.wrist[1]) > .22*old.wrist[2]
                    or abs(w[0]-old.wrist[0]) > .24*old.wrist[2]):
                held.clear()
        held.append(_Rest(f.stamp, x, y, radius, w, f.wrist_stamp))
        if len(held) >= 3 and f.stamp-held[0].t >= .058:
            if self._rest is None:
                self._track.points.clear()
            self._rest = _Rest(f.stamp, median(p.x for p in held), median(p.y for p in held),
                               median(p.radius for p in held),
                               tuple(map(median, zip(*(p.wrist for p in held)))), f.wrist_stamp)

    def _moving(self, b):
        # The first point of the acceleration chord must already have left
        # rest. A secant straddling a hand's sudden start mimics free fall.
        return (b.ball_y-self._rest.y)*RADIUS/self._rest.radius >= .003

    def _fall(self, f):
        """Require two acceleration intervals and a distinct, aligned wrist descent."""
        pts, rest = self._track.points, self._rest
        if (self._confirmed or rest is None or f.stamp-rest.t > .24 or len(pts) < 4
                or f.wrist is None or f.wrist_repeated or f.wrist_stamp <= self._wrist
                or f.wrist_stamp <= rest.wrist_stamp or abs(f.stamp-f.wrist_stamp) > .045):
            return False
        a, b, c, d = list(pts)[-4:]
        if not (self._moving(b) and .075 < d.y < .37 and abs(d.x) < .055 and d.ratio < 1.45
                and max(b.t-a.t, c.t-b.t, d.t-c.t) <= .075):
            return False
        down = (f.ball[1]-rest.y)*RADIUS/rest.radius
        side = (f.ball[0]-rest.x)*RADIUS/rest.radius
        if not .018 <= down <= .14 or abs(side) > .023+.18*down:
            return False
        v0, v1, v2 = (-_slope(p, q) for p, q in ((a, b), (b, c), (c, d)))
        g1 = 2*(v1-v0)/(c.t-a.t)
        g2 = 2*(v2-v1)/(d.t-b.t)
        if not (v2 > .39 and 1.8 < g1 < 20. and 4.5 < g2 < 18.):
            return False
        # Reject a gap decrease caused mostly by the blade approaching the
        # ball. Compare the wrist against the side descent at its own time.
        if (c.up-d.up)/(d.t-c.t) < .7*v2:
            return False
        x, y, r = rest.wrist
        wx, wy, wr = f.wrist
        lead = f.wrist_stamp-d.t
        expected = down+(v2+G*(d.t-c.t)/2)*lead+.5*G*lead**2
        measured = (wy-y)*RADIUS/r
        return (.63*r < wr < 1.58*r and abs(wx-x) < 1.15*r and expected > .002
                and max(.005, .20*expected) < measured < .009+1.95*expected)

    def observe(self, observation):
        """Accept field_receipts.Observation, including empty and multi-frame reads."""
        return self.observe_frames(observation.time, observation.blade, observation.frames)

    def observe_frames(self, time, blade, frames):
        """Camera-only entry point. No encoder, release, phase or outcome channels."""
        if not isfinite(time) or time <= self._time:
            raise ValueError("Feedback timestamps must increase")
        self._time = time
        if blade is None:
            self._track.points.clear()
            self._held.clear()
            self._rest = None
            self._confirmed = False
            return self._empty(time, "missing blade")
        if len(blade) != 3 or not _finite(blade) or not 45 < blade[2] < 178:
            raise ValueError("Invalid observed blade")
        fresh = fall = turn = candidate = False
        reason = "no new frame"
        for f in frames:
            if (f.processed is None or not self._stamp < f.stamp <= f.processed <= time
                    or not isfinite(f.stamp)):
                raise ValueError("Unavailable or unordered side mark")
            self._stamp = f.stamp
            if f.wrist is not None:
                if (f.wrist_stamp is None or f.wrist_processed is None
                        or not f.wrist_stamp <= f.wrist_processed <= time
                        or not -.065 < f.wrist_stamp-f.stamp <= .05
                        or not _finite(f.wrist) or not 0 < f.wrist[2]):
                    raise ValueError("Unavailable wrist mark")
            if f.face is None or f.ball is None:
                if f.wrist is not None:
                    self._wrist = max(self._wrist, f.wrist_stamp)
                fresh, reason = False, "missing face or ball"
                continue
            if not _finite(f.face) or not _finite(f.ball) or f.ball[2] <= 0:
                raise ValueError("Invalid side coordinates")
            self._acquire(f, blade)
            r = self._rest.radius if self._rest else blade[2]*RADIUS/.076
            scale = RADIUS/r
            m = _Mark(f.stamp, (f.ball[0]-f.face[0])*scale, (f.face[1]-f.ball[1])*scale,
                      f.ball[2]/r, (f.ball[0]-blade[0])*scale, (blade[1]-f.ball[1])*scale, f.ball[1])
            fresh, early, rise = self._track.push(m)
            if fresh:
                candidate |= early
                fall = self._fall(f)
                turn |= rise
                reason = "enlarged" if m.ratio >= 1.45 else "measured"
            else:
                reason = "uncertain identity"
            if f.wrist is not None:
                self._wrist = max(self._wrist, f.wrist_stamp)
        pts = self._track.points
        if not pts:
            return self._empty(time, reason)
        p = pts[-1]
        age = time-p.t+self.image_age
        if age > .135:
            return self._empty(time, "stale")
        v = self._track.velocity()
        sigma = .0025+.010*abs(p.ratio-1)+.060*age+1.5*age**2
        if not fresh:
            sigma += .008
        projected = None
        crossing = False
        if v is not None:
            vx, vy = v
            gravity = G if abs(vy) > .055 else 0.
            height = p.y+age*vy-gravity*age**2/2
            crossing = min(p.y, height) <= CONTACT+sigma
            if not crossing and age <= .095 and reason != "uncertain identity":
                projected = p.x+age*vx, height
        engage = bool(fresh and fall and projected is not None and v[1] < -.30)
        self._confirmed |= engage
        return Estimate(time, p.t, age, (p.x, p.y), v, projected, sigma, engage,
                        bool(fresh and turn and self._confirmed and age <= .095), crossing,
                        reason, self._confirmed, bool(fresh and candidate and age <= .095))

    def _empty(self, t, reason):
        return Estimate(t, None, None, None, None, None, None,
                        False, False, False, reason, self._confirmed, False)
