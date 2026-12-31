"""CL2113. Replace the clipped elbow reversal by continuous flexion and extension."""
import json
from pathlib import Path
import numpy as np

from . import high_drive113_skill as raw

MODEL = raw.MODEL.parent/"smooth.json"


def load(files):
    files.update({MODEL,Path(__file__),Path(raw.__file__),Path(raw.motion.__file__),
                  Path(raw.motion.old.__file__)})
    weights = np.asarray(json.loads(MODEL.read_bytes())["weights"],float)
    if weights.shape!=(9,11) or not np.isfinite(weights).all():
        raise ValueError("invalid high forehand readout")
    return weights


def smooth_rates(commands,previous):
    """Conserve the integrated instruction with a smooth early adjustment."""
    padded = np.vstack([np.tile(previous,(3,1)),commands,np.tile(commands[-1],(3,1))])
    kernel = np.array([1.,2.,3.,4.,3.,2.,1.])/16.
    sent = np.stack([np.convolve(u,kernel,"valid") for u in padded.T],axis=1)
    delta = (commands-sent).sum(0)
    pulse = np.sin(np.pi*np.arange(17)/16.)**2
    sent[1:18] += pulse[:,None]*delta/pulse.sum()
    return sent


def elbow(code,start,previous,floor):
    """Quintic bend to rest. Extend through the acquired instant, then coast down."""
    t = np.arange(47)
    at = np.clip(code[10],22.,38.)
    v = np.clip(code[7],.016,.052)
    turn = np.clip(2.*((code[2]-floor)/v+1.25),4.,at-10.)
    curve = at-turn
    u = np.clip(t/curve,0.,1.)
    rise = np.clip((t-curve)/turn,0.,1.)
    ease = np.clip((t-at-1.)/5.,0.,1.)
    bend = start+(floor-start)*u**3*(10.-15.*u+6.*u*u)
    bend += curve*previous*u*(1.-u)**3*(1.+3.*u)
    def ramp(x):
        return x**3*(1.-.5*x)
    forward = turn*ramp(rise)+np.maximum(0.,t-at)
    brake = 5.*ramp(ease)+np.maximum(0.,t-at-6.)
    return bend+v*(forward-brake)


def drive(code,reference,previous,limits):
    step,lo,hi = np.asarray(limits)[:,:5]
    x = np.asarray(reference)[:5]
    prev = np.asarray(previous)[:5]
    tape = smooth_rates(raw.motion.drive(code,reference,previous,limits),prev)
    tape[:,2] = np.diff(elbow(code,x[2],prev[2]*step[2],lo[2]+.020))/step[2]
    tape = np.clip(tape,-.8,.8)
    path = np.clip(x+np.cumsum(tape*step,axis=0),lo,hi)
    return np.clip(np.diff(path,axis=0,prepend=x[None])/step,-.8,.8)


def respond(weights,f,ref,packet,previous,limits):
    x = raw.cue(f,ref,packet)
    if x is not None:
        return drive(raw.decode(f,x@weights),ref,previous,limits)


def extend(base):
    """Keep the original forecast methods, recovery and inherited learning."""
    class Controller(base):
        def __init__(self,*args,early_drive,**kwargs):
            super().__init__(*args,**kwargs)
            if self.response!="hold":
                raise ValueError("CL2113 requires an unchanged held forehand")
            self.early_drive = early_drive

        def cue(self,t,ref,f):
            super().cue(t,ref,f)
            self.early_used = False
            if self.branch!="high_front" or self.early_drive is None:
                return
            tall = self.move.tall
            tape = respond(self.early_drive,tall.f,tall.arm.ref,self.packet,
                           self.high_drive.tape[0],tall.arm.limits)
            if tape is not None:
                self.high_drive.tape = tape
                self.early_used = True
    return Controller
