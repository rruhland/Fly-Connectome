"""Predict a rise using only information available at a confirmed joint exchange."""
from collections import deque
from dataclasses import dataclass

import numpy as np

from .bounce_contact import _arc, candidates


@dataclass(frozen=True)
class Approach:
    issued: float
    contact: float
    incoming: float
    motion: tuple
    command: tuple
    delayed: tuple

    def features(self,mode):
        if mode not in ("full","feedback","ball","delayed"):
            raise ValueError("Unknown impact inputs")
        values = [1.,(self.incoming-.16)/.05]
        if mode!="ball":
            values.extend(self.motion)
        if mode in ("full","delayed"):
            values.extend(self.command if mode=="full" else self.delayed)
        return np.clip(values,-4.,4.)


class Watch:
    """One estimate on a descent. Only acknowledged targets enter the history."""
    def __init__(self,arm,*,window=.075):
        if not .012<window<=.075:
            raise ValueError("Invalid forecast window")
        self.window = window
        self.arm = arm
        self.ball = deque(maxlen=4)
        self.joints = deque(maxlen=7)
        self.last_frame = self.predicted = -np.inf

    def capture(self,row):
        stamp = row["stamp"]
        if not np.isfinite(stamp) or stamp<=self.last_frame or stamp>row["sampled"]:
            raise ValueError("Expected ordered public captures before readout")
        if stamp-self.last_frame>.08 or row["point"] is None or not row["stereo"]:
            self.ball.clear()
        self.last_frame = stamp
        if row["point"] is not None and row["stereo"]:
            self.ball.append([stamp,*row["point"]])

    def exchange(self,row):
        t,ack = row["sampled"],row["ack"]
        if not np.isfinite([t,ack]).all() or t>ack or t<self.last_frame:
            raise ValueError("Invalid observation or acknowledgement time")
        if self.joints:
            prev = self.joints[-1]
            if (not .016<=t-prev[0]<=.055 or prev[1]>t or
                    not np.allclose(prev[2],row["ref"][:5],rtol=0.,atol=1.e-8)):
                self.joints.clear()
                self.ball.clear()
        if row["late"]:
            self.joints.clear()
            self.ball.clear()
            return
        q,ref,issued = [np.asarray(row[k][:5]) for k in ("q","ref","issued")]
        if not np.isfinite([q,ref,issued]).all():
            raise ValueError("Invalid measured motion")
        pose,anchor,target = self.arm.pose(np.stack((q,ref,issued)))
        delta = target[2]-anchor[2]
        gap = target[2]-pose[2]
        self.joints.append((t,ack,issued,pose[2],float(delta/.004),float(gap/.006)))
        if (ack-self.predicted<.14 or len(self.ball)<3 or len(self.joints)<7
                or ack-self.last_frame>.14):
            return
        fit = _arc(np.array(self.ball),ack)
        if fit is None:
            return
        p,v = fit
        height = p[2]-pose[2]-.026
        if height<=0 or v[2]>=-.25 or not np.isfinite(fit).all():
            return
        speed = np.sqrt(v[2]**2+19.62*height)
        lead = (v[2]+speed)/9.81
        if not .012<=lead<=self.window:
            return
        radial = np.linalg.norm(p[:2]+v[:2]*lead-pose[:2])
        if radial>.10:
            return
        self.predicted = ack+lead
        def velocity(i):
            a,b = self.joints[i-1],self.joints[i]
            return float((b[3]-a[3])/(b[0]-a[0])/.12)
        def action(i):
            return self.joints[i][4],self.joints[i-1][4],self.joints[i][5]
        return Approach(ack,float(self.predicted),float(speed**2/19.62),
                        (velocity(-1),velocity(-2),float(lead/.05-1),float(radial/.05)),
                        action(-1),action(-6))


def approaches(data,arm,*,window=.075):
    watch = Watch(arm,window=window)
    frames = {}
    for r in data["samples"]:
        frames.setdefault(r["sampled"],[]).append(r)
    out = []
    for row in data["exchanges"]:
        for r in frames.get(row["sampled"],()):
            watch.capture(r)
        point = watch.exchange(row)
        if point is not None and data["active"] is not None and row["sampled"]>=data["active"]:
            out.append(point)
    return out


def pair(forecasts,events):
    """One-to-one matching only after prediction. Unmatched events have no labels."""
    events = list(events)
    for i,x in enumerate(forecasts):
        if not events:
            break
        nearest = min(events,key=lambda event:abs(event[0]-x.contact))
        if x.issued<nearest[0] and abs(nearest[0]-x.contact)<=.045:
            events.remove(nearest)
            yield i,nearest


def optical(data,arm):
    history = list(data["exchanges"])
    if data.get("terminal_feedback"):
        history.append(data["terminal_feedback"])
    times = {r["sampled"] for r in history}
    seen = [r for r in data["samples"] if r["sampled"] in times]
    return [(r.stamp,r.height) for r in candidates(seen,history,arm)]


class Impact:
    """Bounded-size direct ridge fit to observed height, in metres."""
    def __init__(self,mode="full"):
        self.mode = mode
        size = {"full":9,"feedback":6,"ball":2,"delayed":9}[mode]
        self.gram = np.eye(size)*4.
        self.rhs = np.zeros(size)
        self.count = 0

    def forecast(self,inputs):
        coefficient = np.linalg.solve(self.gram,self.rhs)
        return [float(.16+x.features(self.mode)@coefficient) for x in inputs]

    def learn(self,inputs,observations):
        for i,(_,height) in pair(inputs,observations):
            if not np.isfinite(height) or height<=0:
                raise ValueError("Invalid optical rise")
            x = inputs[i].features(self.mode)
            self.gram += np.outer(x,x)
            self.rhs += x*(height-.16)
            self.count += 1
