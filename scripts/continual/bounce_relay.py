"""Calibrate a brief wrist fallback from overlapping post-release observations."""
import numpy as np

from .bounce_exposure import ExposureClock


class Relay(ExposureClock):
    """The table stream owns release and the regular clock.

    Estimate height in the wrist image relative to the learned hold.
    Use the blade translation to convert back to the original table origin.
    Never copy an estimated position into the measurement history.
    """
    def __init__(self,mode="fit"):
        super().__init__()
        if mode not in ("fit","short","size","flat","latest","fixed","still"):
            raise ValueError("Unknown wrist estimate")
        self.mode = mode
        self.independent = mode in ("latest","fixed","still")
        self.pending = self.anchor = None
        self.last_wrist = None
        self.xx = self.xy = .04**2
        self.used = []
        self.pairs = 0

    def observe(self,track,center,t,point,blade,mark,stamp):
        self.pending = None
        if not track.released or track.rest is None or track.radius is None:
            return
        if self.anchor is None:
            _,_,v,_,by,w = track.rest
            self.anchor = (by-v)*.020/track.radius-.026,by,np.asarray(w,float)
        if mark is None or stamp is None or blade is None:
            return
        if (not -.055<=stamp-t<=(.065 if self.independent else .036) or
                self.last_wrist is not None and stamp<=self.last_wrist):
            return
        self.last_wrist = stamp
        h,by,(x,y,r) = self.anchor
        u,v,a = mark
        if not (.60*r<a<1.60*r and abs(u-x)<2.6*r
                and abs(blade[1]-by)<1.2*track.blade[2]):
            return
        shift = (by-blade[1])*.020/track.radius
        descent = (v-y)*.020/r
        if point is not None:
            target = h+shift-(point[2]-center[2])
            if abs(t-stamp)<=.020 and descent>.035 and .45*descent<target<1.9*descent:
                self.xx += descent**2
                self.xy += descent*target
                self.pairs += 1
            return
        if not self.samples:
            return
        prev,p = self.samples[-1]
        if stamp<=prev:
            return
        slope = float(np.clip(self.xy/self.xx,.65,1.65))
        if self.mode in ("size","fixed"):
            slope = 1.
        z = h+shift-slope*descent
        if not (-.045<z<.42 and abs(z+center[2]-p[2])<.025+3.5*(stamp-prev)):
            return
        pos = p.copy()
        if self.mode not in ("flat","still"):
            pos[2] = center[2]+z
        self.pending = stamp,pos,(z,h+shift-descent,p[2]-center[2])

    def refresh(self,track,center,sampled,table_time,blade,stamp,mark):
        """Allow a later wrist update during a blank table frame only."""
        if (not self.samples or self.samples[-1][0]>=table_time or
                not 0<=sampled-stamp<.068 or
                self.last_wrist is not None and stamp<=self.last_wrist):
            return
        self.observe(track,center,table_time,None,blade,mark,stamp)

    def read(self,t,project):
        result = super().read(t,project)
        if result is not None or not project or not self.samples or self.pending is None:
            return result
        when,p,estimates = self.pending
        gap = t-self.samples[-1][0]
        if not (0<=t-when<.068 and gap<(.135 if self.mode=="short" else .175)):
            return None
        self.used.append((t,when,gap,*estimates))
        return p.copy()
