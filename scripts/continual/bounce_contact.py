"""Post-trial optical evidence. All times are capture or encoder seconds."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rise:
    stamp: float
    height: float
    radial: float
    gap: float


def _track(samples):
    # Split on failed reconstructions or large capture gaps. Never join
    # the end of one sighting to a newly acquired object.
    track = []
    for row in samples:
        t, p = row["stamp"], row["point"]
        if not np.isfinite(t) or (track and t <= track[-1][0]):
            raise ValueError("Expected ordered captures")
        if p is None or (track and t-track[-1][0] > .080):
            if track:
                yield np.array(track)
            track = []
        if p is not None:
            if np.shape(p)!=(3,) or not np.isfinite(p).all():
                raise ValueError("Expected a finite ball center")
            track.append([t,*p,float(row["stereo"])])
    if track:
        yield np.array(track)


def _turns(samples):
    for track in _track(samples):
        z = track[:,3]
        for i in range(1,len(z)-2):
            if z[i-1] <= z[i] or z[i+1] <= z[i]:
                continue
            j = i+1
            while j+1 < len(z) and z[j+1] >= z[j]:
                j += 1
            if j+1 < len(z):
                yield track,i,j


def minima(samples):
    """A simple comparator without a body or any stereo requirement."""
    return [(float(a[i,0]),float(a[j,3]-a[i,3])) for a,i,j in _turns(samples)
            if a[j,3]-a[i,3] >= .045]


def _arc(rows, origin):
    t = rows[:,0]-origin
    p = rows[:,1:4].copy()
    p[:,2] += 4.905*t*t
    basis = np.column_stack((np.ones(len(t)),t))
    coeff = np.linalg.lstsq(basis,p,rcond=None)[0]
    if np.max(np.linalg.norm(basis@coeff-p,axis=1)) > .014:
        return None
    return coeff


def _face(arm, stamps, joints, t):
    i = stamps.searchsorted(t)
    if not 0 < i < len(stamps):
        return None
    a,b = stamps[i-1:i+1]
    if b-a > .060:
        return None
    q = joints[i-1]+(joints[i]-joints[i-1])*((t-a)/(b-a))
    return arm.pose(q)[0]


def candidates(samples, feedback, arm):
    """Intersections close to a moving 76 mm blade with a seen apex.

    A matched hand motion directly over the face can be indistinguishable.
    This diagnostic deliberately excludes forecasts beyond the last frame.
    """
    if len(feedback)<2:
        return []
    stamps = np.array([r["sampled"] for r in feedback])
    joints = np.array([r["q"][:5] for r in feedback])
    if (not np.isfinite(stamps).all() or np.any(np.diff(stamps)<=0)
            or joints.shape!=(len(stamps),5) or not np.isfinite(joints).all()):
        raise ValueError("Expected ordered encoder measurements")
    found = []
    for a,i,j in _turns(samples):
        # Asynchronous views can smear the sample nearest impact.
        # Exclude it from both fits. Use at most three points per side.
        if i < 2 or j-i < 2 or a[j,0]-a[i,0] > .40:
            continue
        if a[i-1:i+2,4].sum() < 2:
            continue
        t = a[i,0]
        before = _arc(a[max(0,i-3):i],t)
        after = _arc(a[i+1:min(j+2,i+4)],t)
        if before is None or after is None:
            continue
        (p,v),(r,w) = before,after
        if w[2]-v[2] < .5:
            continue
        dt = (p[2]-r[2])/(w[2]-v[2])
        when = t+dt
        if not (a[i-1,0] < when < a[i+1,0] and
                v[2]-9.81*dt < -.25 and w[2]-9.81*dt > .25):
            continue
        x,y = p+dt*v,r+dt*w
        if np.linalg.norm(x-y) > .035:
            continue
        impact = (x+y)/2
        impact[2] -= 4.905*dt*dt
        flight = a[j,0]-when
        if flight < .065 or abs(w[2]/9.81+t-a[j,0]) > .055:
            continue
        pose = _face(arm,stamps,joints,when)
        if pose is None or abs(pose[5]) <= .55:
            continue
        normal = pose[3:]*np.sign(pose[5])
        delta = impact-pose[:3]
        along = delta@normal
        radial = np.linalg.norm(delta-along*normal)
        gap = along-.026  # 20 mm ball radius and 6 mm half blade thickness
        # Extrapolating through finite contact tends to intersect below
        # the surface. Measure the observed apex from the contact plane.
        rise = a[j,3]-(impact[2]-gap*normal[2])
        if abs(gap) <= .020 and radial <= .076 and rise >= .045:
            found.append(Rise(*map(float,(when,rise,radial,gap))))
    return found
