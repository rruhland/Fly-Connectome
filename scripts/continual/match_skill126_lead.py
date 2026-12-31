"""Take a learned high return from the emerging ball image rather than the opponent."""
from pathlib import Path
import numpy as np

from . import rally_canopy_calibrate as cal
from . import stroke_phase
from . import rally_action91 as base

MODEL = Path("artifacts/cl1969_rally_canopy/player.npz")


def load(files):
    files.update({Path(__file__),MODEL,*[Path(x.__file__) for x in
        (cal,cal.old,cal.motor,cal.arrival_clock,stroke_phase,stroke_phase.previous,base)],
        Path(cal.motor.ramp.__code__.co_filename)})
    with np.load(MODEL) as a:
        return ((a["x"],a["y"]), (a["rx"],a["ry"]), (a["fx"],a["fy"]), a["correction"])


class Advance:
    def __init__(self, model, limits, role):
        self.eye,self.rear,self.forward,self.correction = model
        self.limits,self.role = limits,role
        self.first = self.predicted = self.active = self.used = None
        self.seen = False
        self.i = 0

    def begin(self, receipt, packet, ref, previous):
        k = self.i
        self.i += 1
        self.seen |= bool(receipt)
        if self.first is None and self.seen and packet is not None and packet[4] < -.85:
            self.first = k
        if self.first is not None and k == self.first+4:
            f = self.predicted = cal.forecast(self.eye, packet)
            if f is not None and f[1] > 1.18 and abs(f[0])>.055 and ref[2]<-.94:
                self.used = k
                self.active = self.approach(f[:6], max(4.,f[6]), ref, previous)
        if self.active is not None:
            j = k-self.used
            return self.active[j] if j < 46 else np.zeros(5)
        return None

    def approach(self, f, offset, ref, previous):
        front = self.role == "front"
        z = cal.motor.code(self.forward if front else self.rear,f)
        z[10] += offset
        if front:
            return cal.steer(z,ref,previous,self.limits,self.correction,46)
        return cal.motor.steer(z,ref,self.limits,previous=previous)


class Strike:
    def __init__(self, drive, prior, forecast, previous, last):
        self.drive,self.f,self.last = drive,np.array(forecast),np.array(last)
        self.guard = base.support.Floor(prior.body,drive.limits,previous)
        self.frames = []
        self.revision = None

    def step(self, packet, q, ref, old):
        k = len(self.frames)
        if k >= 46:
            return old
        self.frames.append(packet)
        q,ref = np.array(q[:5]),np.array(ref[:5])
        if not k:
            self.tape = self.drive.approach(self.f,0.,ref,self.last)
            self.start = 0
        if self.revision is None and k<40:
            observed = cal.motor.renewed(self.frames)
            if observed is not None:
                self.revision = k
                assert observed[0]==k
                y = observed[1]
                if self.f[0]*y[0]>0. and abs(y[0])>=.055 and y[1]>=1.20:
                    bank = self.drive.forward if self.drive.role=="front" else self.drive.rear
                    if cal.motor.code(bank,y)[10]-k >= 10.:
                        self.tape = self.drive.approach(y,-k,ref,self.last)
                        self.start = k
        self.last = self.guard.issue(q,ref,self.tape[k-self.start])
        return self.last
