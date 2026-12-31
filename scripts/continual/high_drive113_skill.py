"""CL2113. An earlier forehand learned at a public optical cue."""
import json
from pathlib import Path
import numpy as np

from . import high_drive113_motion as motion

MODEL = Path("artifacts/cl2113_high_drive/drive.json")
ROLL = .7367


def load(files):
    files.update({MODEL,Path(__file__),Path(motion.__file__),Path(motion.old.__file__)})
    readout = np.array(json.loads(MODEL.read_bytes())["weights"],dtype=float)
    if readout.shape!=(9,11) or not np.all(np.isfinite(readout)):
        raise ValueError("invalid forehand readout")
    return readout


def cue(f, ref, packet):
    """Mirror the incoming motion into a shared right-hand frame."""
    if packet is None or np.shape(packet)!=(6,) or not np.isfinite(packet).all():
        return None
    x,z,t,vx,_,vz = f
    if not (.10<=abs(x)<=.26 and 1.27<=z<=1.39 and .58<=t<=.70 and packet[5]<=-1.05):
        return None
    s = np.sign(x)
    # Emphasize position a tenth of a second before the late plane.
    return np.array([1., (s*(x-.108*vx)-.18)/.04, (z-.108*vz-1.34)/.03,
                     (t-.63)/.03, s*vx/.26, (vz+.2)/.32, (s*ref[0]-.66)/.18,
                     (ref[1]+.63)/.08, (s*(ref[4]+ROLL)-.42)/.20])


def decode(f, target):
    z = np.array(target,copy=True)
    z[..., [0,4,5,9]] *= np.sign(f[0])
    z[..., 4] -= ROLL
    z[..., 10] += 60.*f[2]
    return z


def respond(weights, f, ref, packet, previous, limits):
    x = cue(f,ref,packet)
    if x is None:
        return None
    z = decode(f, x@weights)
    return motion.drive(z,ref,previous,limits)


def extend(base):
    """Honor the inherited cue, recovery and learning around a held high forehand."""
    class Controller(base):
        def __init__(self,*args,early_drive,**kwargs):
            super().__init__(*args,**kwargs)
            if self.response!="hold":
                raise ValueError("CL2113 requires the held high controller")
            self.early_drive = early_drive

        def cue(self,t,ref,f):
            super().cue(t,ref,f)
            self.early = False
            if self.branch!="high_front" or self.early_drive is None:
                return
            tall = self.move.tall
            tape = respond(self.early_drive,tall.f,tall.arm.ref,self.packet,
                           self.high_drive.tape[0],tall.arm.limits)
            if tape is not None:
                self.high_drive.tape = tape
                self.early = True
    return Controller
