"""CL663. Change one spatial coordinate of an observed sequence of arm effects."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from scripts.experimental import tt1065_rotary_transfer as body
from . import follow_motion as prior
from .follow_motion import bridge,job,Follow

ROOT = Path('artifacts/cl663_height_transport')
ROLES = ('rolling','untouched','down65','down35','up35','up65')
DZ = np.array([0.,-.065,-.035,.035,.065])


def tangent(arm,q):
    j = arm.tangent(q)
    j[3:] *= .20
    return np.linalg.solve(j.T@j+.01**2*np.eye(5),j[2])


def field(arm,ref,stride,ticks,n,values):
    # Local changes of the requested position and the preceding velocity.
    q = ref+(values[:,0]+values[:,1])*stride
    ramp = lambda t: min(1.,t/max(1,n-4))
    out = np.zeros_like(values)
    for i,t in enumerate(ticks):
        shift = tangent(arm,q[i])*ramp(t)
        prev = tangent(arm,q[i]-stride*values[i,2])*ramp(t-1)
        out[i,0] = shift/stride
        out[i,2:] = (shift-prev)/stride
    return out


class Translate:
    def __init__(self,arm,stride,coef,ticks,n,values,amount):
        self.arm,self.stride,self.coef = arm,stride,coef
        self.ticks,self.n,self.values,self.amount = ticks,n,values,amount

    def __call__(self,j,q,ref):
        if not j:
            delta = field(self.arm,ref,self.stride,self.ticks,self.n,self.values)
            self.actor = Follow(self.stride,self.coef,self.values+self.amount*delta,self.ticks)
        return self.actor(j,q,ref)


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(body.__file__),body.MODEL))
        self.arm = body.Arm()
        self.train = {r['id'] for r in bridge.load(files)}

    def actors(self,key):
        actor = super().actors(key)[1]
        ticks,base = map(np.stack,zip(*[(actor.t,actor.code),*actor.next]))
        n = round(key[2]*60)
        return [Translate(self.arm,self.stride,self.prior[0],ticks,n,base,z) for z in DZ]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
