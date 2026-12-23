"""Post-hold release comparison. Never part of the tracking or motor decision."""
from collections import deque

import cv2
import numpy as np

from scripts.continual.bounce_aim import axes, inclination, reframe
from scripts.continual.bounce_cadence import Boundary
from scripts.continual.bounce_coupling import Coupling
from scripts.continual.bounce_edge import Edge
from scripts.continual.bounce_smear import Smear


class ProfileComparison:
    """Keep a short prefix around the last lock, never an entire waiting period."""
    def __init__(self,blade,enabled,*,references=(),grip=False):
        self.grip = grip
        self.blade = blade
        self.enabled = enabled
        self.references = references
        self.recent = deque(maxlen=18)
        self.locked = ()
        self.anchors = deque(maxlen=self.recent.maxlen)
        self.locked_anchors = ()
        self.witnesses = []

    def append(self,frame,color,other,clock,blade,pair,rest):
        # References to already processed buffers. No image analysis here.
        if color is None:
            # Never replay a different set of table samples across a gap.
            self.clear()
            return
        self.recent.append((frame,color,other,clock,blade,pair))
        self.anchors.append(rest)
        if rest is not None:
            self.locked = tuple(self.recent)
            self.locked_anchors = tuple(self.anchors)

    def clear(self):
        self.recent.clear()
        self.locked = ()
        self.anchors.clear()
        self.locked_anchors = ()

    def finish(self,released):
        """Only emit numeric timing and counts. Free the frames even on failed fits."""
        self.witnesses = []
        try:
            if not self.locked or not any(row[2] is not None for row in self.locked):
                return None
            if released and self.locked[-1] is not self.recent[-1]:
                return None
            if self.grip:
                from scripts.continual.bounce_early_optical import witnesses
                try:
                    self.witnesses = witnesses(self.locked,self.locked_anchors)
                except (ValueError,TypeError,IndexError,cv2.error,np.linalg.LinAlgError):
                    pass
            result = compare(self.locked,self.blade,self.enabled,released,grip=self.grip)
            if result is not None and self.references:
                try:
                    direction = aligned(self.locked,self.blade,self.enabled,self.references)
                except (ValueError,TypeError,IndexError,cv2.error,np.linalg.LinAlgError):
                    direction = None
                if direction is not None:
                    result["direction"] = direction
            return result
        except (ValueError,TypeError,IndexError,cv2.error,np.linalg.LinAlgError):
            return None
        finally:
            self.clear()


def aligned(window,blade,enabled,references):
    """Replay the existing mark selection with a different image up direction."""
    slope = inclination(blade,references)
    if slope is None:
        return None
    matrix = axes(blade,slope)
    timing = []
    edge = Edge(blade,timing=timing,enabled=enabled)
    guarded = Boundary(blade,timing,"guarded")
    local = Coupling(blade,timing,"contour")
    local.enabled = guarded.enabled = enabled
    detectors = dict(edge=edge,guarded=guarded,local=local)
    times = dict.fromkeys(detectors)
    for (stamp,gray,transform),color,other,clock,center,(ball,wrist) in window:
        timing.append(clock)
        row = reframe(dict(transform=transform,blade=center,ball=ball),matrix)
        for k,detector in detectors.items():
            if detector.released:
                continue
            detector.frame = stamp,gray,row["transform"]
            detector.color = color
            if detector is not edge:
                detector.wrist_color = other
            detector.observe(stamp,row["ball"],wrist,row["blade"])
            if detector.released:
                times[k] = stamp
    candidate = times.pop("local")
    result = dict(method="direction1",slope=round(slope,5),**times)
    if times["guarded"] is not None:
        result["coupling"] = dict(method="contour1",candidate=candidate,
            vetoes=[dict(stamp=t,ball=round(float(down),4),
                         support=None if step is None else round(float(step),4))
                    for t,down,step in local.challenges])
    return result


def compare(window,blade,enabled,released,*,grip=False):
    from scripts.continual.bounce_grip import Grip
    timing = []
    prior = (Grip if grip else Edge)(blade,timing=timing,enabled=enabled)
    candidate = Smear(blade,timing,"check",enabled=enabled)
    guarded = Boundary(blade,timing,"guarded")
    guarded.enabled = enabled
    detectors = dict(ready=prior,candidate=candidate,boundary=guarded)
    times = dict.fromkeys(detectors)
    for frame,color,other,clock,center,pair in window:
        timing.append(clock)
        for k,detector in detectors.items():
            if detector.released:
                continue
            detector.frame = frame
            detector.color = color
            if detector is not prior:
                detector.wrist_color = other
            detector.observe(frame[0],*pair,center)
            if detector.released:
                times[k] = frame[0]
    # A cropped prefix may omit an earlier hold. Reject mismatched replays.
    if times["ready"]!=(window[-1][0][0] if released else None):
        return None
    def advance(key):
        if times["ready"] is None or times[key] is None:
            return None
        return round(1000*(times["ready"]-times[key]),2)

    return dict(method="smear1",frames=len(window),ready=times["ready"],
                candidate=times["candidate"],cue=candidate.cue,
                early_ms=advance("candidate"),
                boundary=dict(method="guarded1",candidate=times["boundary"],cue=guarded.cue,
                              early_ms=advance("boundary"),blocked=len(guarded.blocked)),
                blocked=len(candidate.blocked),profiles=len(candidate.probes))
