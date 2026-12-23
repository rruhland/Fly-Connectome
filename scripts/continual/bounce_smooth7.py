"""Coordinate pitch increments from measured travel and the latest direct command."""
import numpy as np

from .bounce_glide import Glide


def observed_return(samples,marks,width,now,active):
    """Two-view descent after a visible rise. Allow gentle lift without a dead tick."""
    if len(samples)<3 or len(samples)!=len(marks):
        return False
    start,a,b = samples[-3:]
    if (start["sampled"]<active or not .015<a["stamp"]-start["stamp"]<.085
            or not .015<b["stamp"]-a["stamp"]<.085 or b["sampled"]!=now
            or not 0.<=now-b["stamp"]<=.065 or any(s["point"] is None for s in (start,a,b))):
        return False
    _,first,_ = marks[-3]
    _,p,u = marks[-2]
    blade,q,v = marks[-1]
    if any(x is None for x in (first,p,q,blade,u,v)):
        return False
    return (first[1]-p[1]>.45*p[2] and q[1]-p[1]>.25*p[2] and v[1]-u[1]>.25*u[2]
            and .65*p[2]<q[2]<1.5*p[2] and .60*u[2]<v[2]<1.6*u[2]
            and abs(v[0]-u[0])<u[2] and abs(q[0]-blade[0])<.75*width
            and blade[1]-q[1]>1.8*q[2])


def share_lift(step,vertical):
    """Spread a concentrated vertical lift without increasing total face tilt.

    Keep mixed commands intact for differential steering and recovery. Blend
    toward one common increment for all three parallel pitch axes. Use
    whichever is smaller in magnitude, a pitch-preserving or a vertical
    lift-preserving increment. The caller clips to actual joint room.
    """
    if (np.any(vertical>=0.) or np.any(step>0.) or
            -step.min()<np.deg2rad(.35) or step.min()>.5*step.sum()):
        return step
    common = max(step.mean(),(step@vertical)/vertical.sum())
    portion = .40
    if common>step[2]:
        portion = min(portion,-.25*step[2]/(common-step[2]))
    return step+portion*(common-step)


class Coordinated(Glide):
    """Share a lift across the arm and brake changes opposed by actual motion.

    Position and velocity are differences of observed readings. No carried
    increments, synthetic ball positions, or motion during optical holds.
    """
    def __init__(self,*,share=True,feedback=True):
        super().__init__()
        self.share = share
        self.feedback = feedback
        self.stamp = self.encoder = None
        self.turn = False

    def shape(self,step,offset,vertical,samples,marks,width,now,active):
        if self.stamp is None or not .016<=now-self.stamp<=.055:
            self.encoder = None
        self.stamp = now
        self.turn = observed_return(samples,marks,width,now,active)
        if self.share and np.all(offset<=0.):
            step = share_lift(step,vertical)
        return super().shape(step,offset,vertical,samples,marks,width,now,active)

    def apply(self,step,offset,measured,vertical):
        prior = self.previous
        old,self.encoder = self.encoder,measured.copy()
        out = super().apply(step,offset,measured,vertical)
        if prior is None or old is None or not self.feedback or not np.any(out):
            return out
        previous = offset-prior
        actual = measured-old
        # Pass an individual axis through zero commanded velocity before
        # reversing. The physical servo continues closing its existing error.
        # On the next fresh request, allow two counts of acceleration against
        # substantial encoder travel. Never store the suppressed correction.
        reversing = previous*out<0.
        loading = (actual*out<0.) & (abs(actual)>=np.deg2rad(.26))
        limit = np.maximum(0.,np.sign(out)*previous)+np.deg2rad(.17)
        # At an observed turnaround the table and wrist already see the
        # return. Keep a small upward brake when the learner asks to lift.
        brake = np.maximum(np.minimum(out,0.),-np.deg2rad(.17)) if self.turn else 0.
        result = np.where(reversing,brake,np.where(loading,np.clip(out,-limit,limit),out))
        if np.any(out!=result) and (not self.reversals or self.reversals[-1]!=self.stamp):
            self.reversals.append(self.stamp)
        return result
