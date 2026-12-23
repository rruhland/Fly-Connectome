"""Camera-local desk mode. No motor transport or saved camera calibration."""
import numpy as np

from scripts.continual.bounce_desk import Vertical, blade_reference


class Desk:
    def __init__(self,arm,roll,blade,fast):
        self.arm,self.roll = arm,roll
        self.blade = np.asarray(blade,float)
        self.key = ("auto",fast)
        self.quality = dict(profile="desk1",fast=fast,blade=self.blade.tolist())

    @classmethod
    def acquire(cls,arm,q,data,fast):
        # Treat the user's natural drop pose as level. Never change encoder zeros.
        angles = np.arange(-90.,91.)
        qs = np.tile(np.asarray(q,float),(len(angles),1))
        qs[:,4] += np.deg2rad(angles)
        roll = float(angles[np.argmax(arm.pose(qs)[:,5])])
        return cls(arm,roll,blade_reference(data["table"]),fast)

    def status(self):
        return self.quality


class DeskFrames:
    """Date each mark once. No artificial wait for a future wrist sample."""
    def __init__(self,blade,start):
        self.track = Vertical(blade)
        self.after = start

    def take(self,data,through):
        for row in data["table"]:
            t = row["stamp"]
            if not self.after<t<=through:
                continue
            self.after = t
            key = row["mode"],row["fast"]
            wrist = next((r for r in reversed(data["arm"]) if r["stamp"]<=t),None)
            b = None
            if wrist and t-wrist["stamp"]<.065 and (wrist["mode"],wrist["fast"])==key:
                b = wrist["ball"]
            yield t,key,row["blade"],None,(row["ball"],b)

    def point(self,t,blade,pair,center):
        height = self.track.observe(t,pair[0],pair[1],blade)
        if height is not None:
            return center+[0.,0.,height]
        return None
