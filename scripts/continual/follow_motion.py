"""CL640. Use public sensory evidence through and beyond a forecast time."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import effect_spacing as practice
from .effect_spacing import job,bridge,times,codes,interpolate,Follow

ROOT = Path('artifacts/cl640_follow_motion')
ROLES = ('rolling','single','short','online','scrambled')


def memory(samples,stride):
    m = bridge.fit(samples,stride)
    coef = bridge.coefficients(m)
    gram = m[:,:-1,:-1]+np.diag([2.,8.,8.,8.,16.,16.,32.,32.])
    gram /= len(samples)
    return coef,gram,(gram@coef[...,None])[...,0]


class Update(Follow):
    def __init__(self,stride,prior,values,ticks,shuffle):
        coef,gram,rhs = prior
        super().__init__(stride,coef.copy(),values,ticks)
        self.gram,self.rhs = gram.copy(),rhs.copy()
        self.shuffle = shuffle
        self.next_tick = dict(zip(ticks[:-1],ticks[1:],strict=True))
        self.r = np.empty((bridge.H+1,5))
        self.start = np.empty((bridge.H+1,4,5))
        self.labels = np.empty((bridge.H+1,5))

    def __call__(self,j,q,ref):
        dq = np.zeros(5) if j==0 else (q-self.previous)/self.stride
        state = np.stack(((q-ref)/self.stride,dq,self.last,self.older))
        if j:
            h = np.arange(1,j+1)
            delta = (ref-self.r[:j][::-1])/(h[:,None]*self.stride)
            end = np.broadcast_to(state[:3],(j,3,5))
            x = np.concatenate((delta[:,None],end,self.start[:j][::-1]),axis=1)
            self.gram[:j] += x@x.transpose(0,2,1)
            self.rhs[:j] += (x@self.labels[:j][::-1,:,None])[...,0]
            left = self.next_tick.get(j,self.t)-j
            i = max(1,left)-1
            if i<j:
                self.coef[i] = np.linalg.solve(self.gram[i],self.rhs[i])
        u = super().__call__(j,q,ref)
        self.r[j],self.start[j] = ref,state
        self.labels[j] = np.roll(u,1) if self.shuffle else u
        return u


class Learned:
    def __init__(self,files,limits):
        files.update((Path(__file__),Path(job.__file__),Path(practice.__file__)))
        self.stride = limits[0].copy()
        samples,self.keys,_ = bridge.examples(bridge.load(files),limits)
        self.prior = memory(samples,self.stride)
        self.durations = np.rint(self.keys[:,2]*60).astype(int)
        self.effects = np.zeros((len(self.keys),bridge.H+1,4,5))
        for i,(_,n,r,s,u) in enumerate(samples[5::8]):
            self.effects[i,:n] = codes(r,s,self.stride,np.arange(n))
            self.effects[i,n:,0] = self.effects[i,n-1,0]

    def actors(self,key):
        n = round(key[2]*60)
        ticks = times(n)
        before = [interpolate(self.effects,self.durations,j/n) for j in ticks]
        more = np.arange(n+4,bridge.H+4,4).clip(max=bridge.H)
        after = [self.effects[np.arange(len(self.keys)),np.minimum(self.durations+j-n,bridge.H)]
                 for j in more]
        values = np.stack([bridge.effect(self.keys,a,key) for a in before+after])
        all_ticks = np.r_[ticks,more]
        k = len(ticks)-1
        return [Follow(self.stride,self.prior[0],values[k:],all_ticks[k:]),
                Follow(self.stride,self.prior[0],values,all_ticks),
                Update(self.stride,self.prior,values,all_ticks,False),
                Update(self.stride,self.prior,values,all_ticks,True)]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Learned):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
