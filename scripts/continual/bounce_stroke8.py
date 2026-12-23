"""Shape CL694's pitch effort using the executed lift and observed ball motion."""
import numpy as np

from .bounce_damping import Damping
from .bounce_rebound8 import Rebound8
from .bounce_smooth7 import Coordinated


class Stroke8(Coordinated):
    """Use the executed lift as a scale, never as a queued sequence of poses.

    All arguments are local radians. Negative steps in all three axes raise
    the face at this grip. Optical holds, stuck-ball recovery, the per-axis
    limits and the final clip remain the owner's responsibility.
    """
    def __init__(self):
        super().__init__()
        self.rebound = Rebound8()
        self.peak = np.zeros(3)
        self.phases = []
        self.unloading = False

    def pause(self):
        self.rebound.clear()
        self.encoder = self.stamp = None
        self.peak.fill(0.)

    def apply(self,step,offset,measured,vertical):
        if self.previous is None:
            if not np.any(step):
                # CL694 can leave the first exchange idle. Don't treat
                # that read as the opening, or the ramp mutes the lift.
                return step
            # The elbow has the most leverage and earliest response here.
            # Share the initial change, with room for a second smaller step
            # on an observed fall. Don't amplify a weak or mixed proposal.
            if np.all(step<=0.) and np.any(step<0.):
                share = np.array([.21,.48,.31])
                total = min(-step.sum(),np.deg2rad(3.4))
                step = -np.minimum(-step.min(),total*(.8*share+.2*step/step.sum()))
            return super().apply(step,offset,measured,vertical)

        self.peak = np.maximum(self.peak,-offset)
        phase = self.rebound.phase(self.stamp)
        if self.unloading or self.encoder is None:
            return super().apply(step,offset,measured,vertical)
        previous = offset-self.previous
        actual = measured-self.encoder
        # With the short flight of a dropped ball, waiting for visible
        # separation before braking can place the whole downstroke on the
        # next contact. Begin yielding while the encoders are still rising.
        if (self.rebound.approach and self.rebound.last is not None
                and self.rebound.previous[0]==self.rebound.last
                and 0<=self.stamp-self.rebound.last<=.065
                and measured@vertical>.00055 and actual@vertical>0. and offset@vertical>.008):
            # The first fall can be tall. On repeat, keep driving until
            # the ball actually reaches the near-face band, in ball radii.
            gap = self.rebound.previous[3]
            if gap<(3.8 if self.rebound.events else 11.):
                phase = "recover"
        if phase=="rise" and self.rebound.previous[3]>6.5 and self.rebound.speed>18.:
            # Leave room for a higher observed flight until it slows.
            phase = "recover"
        if phase is None or not np.any(self.peak):
            out = super().apply(step,offset,measured,vertical)
            limit = np.deg2rad(.38)
            return np.clip(out,-limit,limit)
        self.phases.append([self.stamp,phase])
        self.encoder = measured.copy()
        if phase=="recover":
            # Return part of the lift. Never cross the resting position.
            room = np.maximum(0.,-offset)
            out = np.minimum(room,np.clip(.27*room+.04*actual,0.,np.deg2rad(.36)))
        else:
            # Take up slack on separation, add lift as the rise slows.
            # A low rebound leaves little time to reverse a loaded arm.
            # The previous measured stroke sets the scale of the correction.
            fraction = {"rise":.58,"apex":.64,"return":.68}[phase]
            room = np.maximum(0.,self.peak+offset)
            lift = np.clip(fraction*room+.16*actual,0.,room)
            out = np.clip(.18*step-.82*lift,-np.deg2rad(.75),0.)
        # Bound abrupt reversals including those from recovery to lift.
        # Never continue the old direction to meet an acceleration budget.
        limit = np.deg2rad(.58)
        out = np.clip(out,np.minimum(0.,previous-limit),np.maximum(0.,previous+limit))
        return Damping.apply(self,out,offset,measured,vertical)
