"""Select between acquired movements on the same measured arm and optical track."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
from . import rally_action91_live as live

PATH=Path("artifacts/cl2118_crosscourt/choice.json")


@dataclass(frozen=True)
class Choice:
    lag: float
    read: bool
    timing: bool

    def __post_init__(self):
        if (not np.isfinite(self.lag) or not 0.<self.lag<=1. or
             type(self.read) is not bool or type(self.timing) is not bool):
            raise ValueError("invalid acquired support")

    def decide(self,late,forecast,q,ref):
        if late.use is None:
            raise ValueError("not yet observed")
        drift=late.stroke.reads[0][1][2]+live.motor.K/60.-forecast[2]
        measured=q[2]-ref[2]
        if not np.isfinite([drift,measured]).all():
            raise ValueError("invalid read")
        return bool(late.use and ((self.timing and abs(drift)>live.motor.K/60.)
                            or (self.read and measured>=self.lag)))


def load(files):
    files.update({PATH,Path(__file__),Path(live.__file__)})
    return Choice(**json.loads(PATH.read_bytes())["policy"])


class Transfer:
    def __init__(self,model,policy,limits,forecast,previous,last):
        self.late=live.Wide(model,limits,forecast,previous,last)
        self.policy=policy
        self.forecast=np.array(forecast)
        self.use=None

    def step(self,x,q,ref,old):
        if self.use is False or len(self.late.stroke.frames)>=46:
            return old
        new=self.late.step(x,q,ref,old)
        if self.use is None and self.late.use is not None:
            self.use=self.policy.decide(self.late,self.forecast,q,ref)
        return new if self.use else old


def extend(base,policy):
    class Controller(base):
        def point(self):
            super().point()
            self.transfer=None

        def cue(self,t,ref,f):
            super().cue(t,ref,f)
            self.transfer=None
            if self.branch=="rejoin":
                self.transfer=Transfer(self.wide_skill,policy,self.limits,f,self.previous_q,self.previous)

        def step(self,receipt,x,q,ref,view):
            u=super().step(receipt,x,q,ref,view)
            if self.ordinary.recovering:
                self.transfer=None
            if self.transfer is None:
                return u
            new=self.transfer.step(x,q,ref,u)
            self.previous=np.array(new[:5])
            return new
    return Controller
