"""Use encoder evidence and compare the online inverse with its table prior."""
import numpy as np

from .bounce_body import vector
from .bounce_pitch import PITCH
from .bounce_travel import Travel


def eligible(mode,rows,q,stride):
    """Screen completed intervals before inverse fitting and scoring.

    Reconstruct the measured starting angle from its issued reference
    and tracking error. No commanded movement counts as measured travel.
    """
    displacement = q-(rows[:,0]+rows[:,1]*stride)
    moved = abs(displacement)>np.deg2rad(.13)
    action = rows[:,5]*stride
    if mode=="moved":
        return moved
    if mode=="still":
        return ~moved
    if mode=="aligned":
        return moved & (action*displacement>0.)
    if mode=="active":
        return abs(action)>np.deg2rad(.13)
    if mode=="rest":
        return abs(action)<=np.deg2rad(.13)
    if mode=="accel":
        # Restrict aligned intervals to starts with little prior motion.
        return (displacement*action>0.) & (abs(rows[:,2]*stride)<np.deg2rad(.13)) & moved
    raise ValueError("Unknown interval mask")


class Contrast:
    """Compare the acquired and updating inverse on the identical current state."""
    def __init__(self,learner,mode):
        if mode not in ("up","down","opening","later","strike","away"):
            raise ValueError("Unknown inverse comparison")
        self.learner,self.mode = learner,mode
        self.original = learner.model.command
        self.lift_deltas = []
        learner.model.command = self.command

    def command(self,goal,velocity,remaining):
        a = self.original(goal,velocity,remaining)
        learner = self.learner
        if learner.start is None:
            return a
        model = learner.model
        t = float(np.clip(remaining,2.,len(model.gram)))
        h = int(t)
        def prior(h):
            # Only even horizons are fitted on the 30 Hz hardware clock.
            return learner.original(h) if h%2 else learner.prior[h//2-1]
        c = prior(h)
        if t>h:
            c = c+(t-h)*(prior(h+1)-c)
        aim = goal+(t-remaining)*velocity
        x = np.vstack(((aim-model.state[0])/(model.stride*t),velocity/model.stride,model.state[1:]))
        base = c@x
        early = len(learner.history)<4
        if self.mode=="opening" and not early:
            return a
        if self.mode=="later" and early:
            return base
        up = self.mode!="down"
        if self.mode in ("strike","away"):
            up = (remaining<=4.)==(self.mode=="strike")
        a[PITCH] = (np.minimum if up else np.maximum)(a[PITCH],base[PITCH])
        if self.mode=="up":
            # Snapshot before the player clips or rescales the action.
            self.lift_deltas.append((learner.tick,base[PITCH]-a[PITCH]))
        return a

    def lift_report(self,log,active):
        """Same-state proposal differences on completed exchanges only."""
        if active is None or self.mode!="up":
            return None
        # A bus exchange spans two table ticks. Multiple inverse reads in
        # one exchange count once. Ignore an interrupted final proposal.
        changes = {}
        for tick,delta in self.lift_deltas:
            i = tick//2
            if i>=len(log) or log[i]["sampled"]<active:
                continue
            degrees = np.degrees(delta*self.learner.stride[PITCH])
            changes[i] = max(changes.get(i,0.),float(degrees.max()))
        if not changes:
            return None
        changed = [i for i,value in changes.items() if value>=360/4095]
        first = round(1000*(log[min(changed)]["sampled"]-active)) if changed else None
        return dict(compared=len(changes),changed=len(changed),first_ms=first,
                    peak_deg=round(max(changes.values()),5))


class Clearance:
    """Correct small changes of direction while preserving zero commands.

    An offset is spent only once per direction. Feedback about the correction
    uses the acknowledged displacement, including rounding and clipping.
    """
    def __init__(self,*,mode="learned"):
        if mode not in ("learned","lift","fixed","slow","fast"):
            raise ValueError("Unknown clearance model")
        self.body = Travel()
        self.mode = mode
        self.bias = np.zeros(3)
        self.pending = None

    def amount(self):
        body = self.body
        w = body.weights()
        if self.mode=="fixed":
            w = np.full_like(w,1/len(w))
        slack = (body.slack*w).sum(axis=0)
        if self.mode=="slow":
            slack += .55*(w*(body.speed<=12)).sum(axis=0)
        if self.mode=="fast":
            slack += .55*(w*(body.speed>12)).sum(axis=0)
        return slack

    def apply(self,q,ref,action,stride,lower,upper):
        self.body.observe(q,ref)
        result = vector(action)
        request = np.degrees(result[PITCH]*stride[PITCH])
        direction = np.sign(request)
        if self.mode=="lift":
            direction = np.minimum(direction,0.)
        extra = np.minimum(2*abs(request),np.maximum(0.,self.amount()-direction*self.bias))
        change = np.deg2rad(request+direction*extra)
        result[PITCH] = np.clip(change/stride[PITCH],lower,upper)
        self.pending = vector(ref)[PITCH],request,direction*extra
        return result

    def acknowledge(self,issued):
        if self.pending is None:
            raise ValueError("No pending clearance estimate")
        ref,request,extra = self.pending
        self.body.acknowledge(issued)
        delta = np.degrees((vector(issued)[PITCH]-ref))-request
        self.bias += np.clip(delta,np.minimum(extra,0.),np.maximum(extra,0.))
        self.pending = None
