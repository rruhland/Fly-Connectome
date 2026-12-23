"""Local hand-eye registration using a supported level paddle and ball contact."""
from dataclasses import replace

import numpy as np

from .bounce_body import vector
from .bounce_mount import Mounted
from .bounce_pan import Pan
from .bounce_wrist import attach, mono, tool


class DropCue:
    """Look for descent from a briefly steady stereo sighting over the blade."""
    def __init__(self,center):
        self.center = center
        self.last = self.held = None

    def observe(self,t,mark,stereo):
        if mark is None:
            return None
        current = np.asarray(mark,float)
        old,self.last = self.last,(t,current)
        if old is None or not .015 <= t-old[0] <= .15:
            self.held = None
            return None
        step = current[:2]-old[1][:2]
        if stereo is not None:
            offset = stereo-self.center
            if (.08<offset[2]<.42 and np.linalg.norm(offset[:2])<.075
                    and np.linalg.norm(step)<.20*current[2]):
                self.held = t,current,stereo.copy()
        if self.held is None:
            return None
        stamp,base,point = self.held
        dx,dy = current[:2]-base[:2]
        scale = .020/base[2]
        speed = step[1]*scale/(t-old[0])
        if not (0<t-stamp<=.18 and .30<speed<3.5 and dy>.48*base[2]
                and abs(dx)<1.4*base[2] and .6<current[2]/base[2]<1.65):
            return None
        # Use the held diameter for this interval. The moving silhouette
        # would bias monocular depth through the enlarged long axis.
        estimate = point-[0.,0.,dy*scale]
        if estimate[2]-self.center[2]>.04:
            return estimate
        return None


class WarmFlight:
    """Feed the last two optical readouts without inventing earlier commands."""
    def __init__(self,flight,held):
        self.flight = flight
        self.held = list(held)
        self.shift = 2*len(held)

    def update(self,tick,packet,plane):
        if packet is None:
            self.held.clear()
            return None
        for i,prior in enumerate(self.held):
            self.flight.update(tick+2*i,prior,plane)
        self.held.clear()
        result = self.flight.update(tick+self.shift,packet,plane)
        if result is not None:
            deadline,xy,velocity = result
            return deadline-self.shift,xy,velocity


def anchor(rig,arm,q,blade,wrist):
    """Use median center marks from a stationary 40 mm ball on the red face.

    PAN aligns the fixed bearing with the observed blade. Translate the wrist
    origin in the tool frame so its sphere inversion agrees at contact.
    The lens orientations and focal lengths otherwise come from the survey.
    """
    q = vector(q)
    wrist = np.asarray(wrist,float)
    if wrist.shape!=(3,) or not np.isfinite(wrist).all() or wrist[2]<=0 or blade is None:
        raise ValueError("Need an observed blade and a positive ball radius")
    pose = arm.pose(q)[0]
    follow = Pan(rig.fixed)
    # The caller has already aggregated a stationary series. Apply the
    # same bearing correction as two identical confirmed observations.
    follow.observe(0.,pose,blade)
    fixed = follow.observe(.05,pose,blade)
    if fixed is None:
        raise ValueError("Blade outside the local survey")
    center,axes = tool(arm,q)
    observed = mono(attach(rig.wrist,arm,q),wrist)
    delta = center+[0.,0.,.026]-observed
    local = replace(rig.wrist,origin=rig.wrist.origin+axes.T@delta)
    # At the operator's level pose, choose the roll with most upward normal.
    # This changes the motor's grip model, never the encoder zeros or target.
    angles = np.arange(-80.,80.,.25)
    roll = float(max(angles,key=lambda r:Mounted(arm,r).pose(q)[0,5]))
    return replace(rig,fixed=fixed,wrist=local),roll
