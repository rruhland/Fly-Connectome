"""CL465. Transfer sensor feedback weights separately from movement weights."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import local_inverse as local
from .local_inverse import test

ROOT = Path('artifacts/cl465_split_feedback')
ROLES = ('feedback','movement')


class Split(test.snapshot.reciprocal.Player):
    def __init__(self,p,role):
        super().__init__(p.arm,np.stack((p.stride,p.lo,p.hi)),p.model,p.effect,True)
        self.local = deepcopy(self.model)
        local.temporary(self.local,'diagonal')
        self.feedback = role=='feedback'

    def step(self,x,q):
        self.local.observe(q,self.ref if self.tick else q,True)
        u = super().step(x,q)
        self.local.record(u)
        return u

    def coefficients(self,k):
        slow = np.linalg.solve(self.model.gram[k],self.model.target[k])
        fast = np.linalg.solve(self.local.gram[k],self.local.target[k])
        a,b = (slow,fast) if self.feedback else (fast,slow)
        return np.concatenate((a[:2],b[2:]))

    def read(self,q):
        left = self.deadline-self.tick
        t = np.clip(left,2.,len(self.model.gram))
        j = int(t)-1
        c = self.coefficients(j)
        if t>j+1:
            c += (t-j-1)*(self.coefficients(j+1)-c)
        ref,tracking,v = self.model.state
        baseline = c[0]*(self.rest-ref)/(self.stride*t)+c[2]*tracking+c[3]*v
        pool = self.cue@self.axis
        tangent = self.cue-np.outer(pool,self.axis)
        drive = np.outer(self.axial,self.effect[0])@(pool/60)
        steer = ((self.cross@tangent.T)@self.effect[1])/self.scale
        return baseline+((c[1]+c[0]*(t-left)/t)*drive+c[0]*steer/t)/self.stride


def build(role,base,factor):
    bus = test.snapshot.restore(slow=True)
    bus.player = Split(bus.player,role)
    return test.interface.Limited(bus,False).step


def run(slot):
    from . import achieved_drop as base
    write = base._write
    def save(path,data):
        for f in (Path(test.__file__),Path(local.__file__),Path(__file__)):
            data['pins'][str(f.resolve().relative_to(Path.cwd()))] = base.digest(f)
        write(path,data)
    with patch.multiple(test,ROOT=ROOT,ROLES=ROLES,build=build),patch.object(base,'_write',save):
        test.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
