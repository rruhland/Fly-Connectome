"""CL689. Keep observed movement rates near the goal independent of wait time."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import expanded_effects as bank
from .expanded_effects import prior,bridge,job,Follow

ROOT = Path('artifacts/cl689_physical_time')
ROLES = ('rolling','untouched','stable_only','time','speed','both')


def map_tick(durations,n,t,window):
    if t>=n-window:
        return np.minimum(durations+t-n,bridge.H)
    return t*(durations-window)/(n-window)


def transfer(model,key,ticks,timing,speed):
    d = model.durations
    n = round(60*key[2])
    window = min(12,min(n,int(d.min()))//2)
    assert window>0
    values = []
    for j in ticks:
        if timing:
            t = map_tick(d,n,j,window)
            left = t.astype(int)
            right = np.minimum(left+1,bridge.H)
            a = (t-left)[:,None,None]
            i = np.arange(len(d))
            effect = (1.-a)*model.effects[i,left]+a*model.effects[i,right]
        elif j<=n:
            effect = prior.interpolate(model.effects,d,j/n)
        else:
            effect = model.effects[np.arange(len(d)),np.minimum(d+j-n,bridge.H)]
        if speed:
            # Cancel bridge.effect's original duration normalization.
            effect[:,1:] *= (key[2]/model.keys[:,2])[:,None,None]
            if j<n-window:
                effect[:,1:] *= ((d-window)/(n-window))[:,None,None]
        values.append(bridge.effect(model.keys,effect,key))
    return np.stack(values)


class Readout(bank.Readout):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(bank.__file__),bank.ROOT/'results.json'))

    def actors(self,key):
        m = self.models[3]
        original = prior.Learned.actors(self,key)[1]
        ticks,values = bank.states(prior.Learned.actors(m,key)[1])
        alternatives = [values]+[transfer(m,key,ticks,t,s) for t,s in ((1,0),(0,1),(1,1))]
        return [original,*[Follow(self.stride,self.prior[0],v,ticks) for v in alternatives]]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
