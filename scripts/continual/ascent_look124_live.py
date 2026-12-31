"""CL2124. Apply a single acquired high-forehand response over the held controller."""
import json
from pathlib import Path
import numpy as np

from . import ascent_look124 as motion

MODEL = motion.ROOT/"movement.json"


def load(files):
    files.update({MODEL,Path(__file__),Path(motion.__file__),
              *[Path(m.__file__) for m in (motion.arc,motion.arc.prior,motion.arc.prior.camera,
                                motion.arc.TRACK,motion.arc.optical)]})
    rates = np.asarray(json.loads(MODEL.read_bytes())["rates"],float)
    if rates.shape!=(10,) or not np.isfinite(rates).all() or np.max(abs(rates))>.55:
        raise ValueError("invalid high movement")
    return rates


class Reading:
    def __init__(self,rates):
        self.rates = rates
        self.reader = motion.Read()
        self.change = None

    def observe(self,drive,k,packet):
        if self.change is not None or k>=len(drive.tape):
            return
        alert = self.reader.observe(drive,k,packet)
        if alert is not None and alert.active:
            self.change = k
            drive.tape = motion.pulse(drive.tape,alert,self.rates)


def extend(base):
    """The inherited public controller retains recovery and its ordinary writes."""
    class Controller(base):
        def __init__(self,*args,ascent,**kwargs):
            super().__init__(*args,**kwargs)
            if self.response!="hold":
                raise ValueError("early ascent requires the held high response")
            self.ascent = ascent

        def point(self):
            super().point()
            self.ascent_reading = None

        def cue(self,t,ref,f):
            super().cue(t,ref,f)
            self.ascent_reading = (Reading(self.ascent)
                  if self.branch=="high_front" and self.ascent is not None else None)

        def command(self,t,u):
            if self.ascent_reading is not None and self.branch=="high_front":
                self.ascent_reading.observe(self.high_drive,t-self.finish,self.packet)
            return super().command(t,u)
    return Controller
