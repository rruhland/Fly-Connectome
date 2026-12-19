"""CL594. Predict persistence of transverse motion with one vote per encounter."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import unmasked_axis as source
from .unmasked_axis import runner,learned,prior

ROOT = Path('artifacts/cl594_drift_echo')
ROLES = ('online','reverse','half')


class Memory:
    def __init__(self,role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.trace = []
        self.previous = self.current = None
        self.num = 0.
        self.den = .04**2
        self.pair = (0.,0.)

    def read(self,t,end,v):
        if self.current is not None and t>self.end and end>self.end+5:
            self.previous = self.current
            self.num += self.pair[0]
            self.den += self.pair[1]
            self.trace.append(None)
        self.end = end
        change = np.zeros_like(v)
        if self.previous is not None:
            x,extra = self.previous
            self.pair = float(x@(v+extra)),float(x@x)
            beta = float(np.clip((self.num+self.pair[0])/(self.den+self.pair[1]),-1.,1.))
            gain = dict(online=beta,reverse=-beta,half=.5)[self.role]
            change = gain*v
            change *= min(1.,.08/max(1.e-9,np.linalg.norm(change)))
            first = t if self.trace[-1] is None else self.trace[-1]['first']
            self.trace[-1] = dict(first=first,last=t,fit=beta,applied=gain,
                                  speed=float(np.linalg.norm(v)),change=change.tolist())
        self.current = (v.copy(),change.copy())
        return change


def transform(survey,role,make,*args):
    step = learned.build(survey,'success',make,*args)
    p = step.__self__.player
    p.echo = Memory(role)
    update = p.update
    def read(packet):
        update(packet)
        v = packet[2]
        p.cue[0] += p.echo.read(p.tick,p.deadline,v-p.axis*(p.axis@v))
    p.update = read
    return step


if __name__=='__main__':
    with patch.object(runner,'condition',source.condition):
        runner.run(int(sys.argv[1]),ROOT,ROLES,transform,(Path(__file__),Path(source.__file__),Path(learned.__file__)))
