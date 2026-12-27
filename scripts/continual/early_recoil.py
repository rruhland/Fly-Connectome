"""CL1929. Conditional revision on the first measured optical rebound."""
import numpy as np
from . import rebound_curve as camera

NAMES = ("base","broad","revert","replace","soft","always","reverse","original","fixed")


def cue(frames):
    for j,d in enumerate(frames):
        if not d["gate"]["verified"]:
            continue
        hit = camera.contacts(frames[:j+1])
        reading = camera.lesson(hit[:1])
        if reading:
            return float(d["gate"]["read"]),reading["r"]
    return None,None


def command(prior,broad,recovery,reads,t,level):
    """All arrays of rate coefficients on the same current observation."""
    reads = np.asarray(reads,float)
    if prior.shape!=broad.shape or prior.shape!=recovery.shape or len(prior)!=len(reads):
        raise ValueError("Expected aligned rate vectors")
    if t is None:
        return np.stack([prior,*([broad]*6),prior])
    if not np.isfinite([t,level]).all():
        raise ValueError("Bad cue")
    present = (reads>=t-1.e-10)[:,None]
    select = float(level>=.58)
    ramp = np.clip((level-.54)/.08,0.,1.)
    def after(value,weight,early=broad):
        return np.where(present,(1.-weight)*early+weight*value,early)
    return np.stack([prior,broad,after(prior,select),after(recovery,select),after(recovery,ramp),
                     after(recovery,1.),after(recovery,1.-select),after(recovery,1.,prior)])
