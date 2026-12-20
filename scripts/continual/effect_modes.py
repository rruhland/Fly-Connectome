"""CL658. Learn orthogonal modes from variation within each observed movement."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import follow_motion as prior
from .follow_motion import bridge,job,Follow,codes

ROOT = Path('artifacts/cl658_effect_modes')
K = 6
ROLES = ('rolling','untouched',*(f'{name}{i}' for name in ('plus','minus') for i in range(K)))
WEIGHTS = np.vstack([np.zeros(K),np.eye(K),-np.eye(K)])
LEAD = 32


def modes(examples):
    assert examples.ndim==5
    center = examples-examples.mean(axis=1,keepdims=True)
    a = center.reshape(-1,np.prod(center.shape[2:]))
    _,s,v = np.linalg.svd(a,full_matrices=False)
    # Fix signs by the largest coefficient for stable action labels.
    sign = np.sign(v[np.arange(K),np.argmax(abs(v[:K]),axis=1)])
    basis = v[:K]*(sign*s[:K]/np.sqrt(len(a)))[:,None]
    return basis.reshape(K,*center.shape[2:]),s[:K]**2/(s@s)


def normalize(values,n):
    time = np.r_[np.arange(LEAD)*n/LEAD,n+np.arange(bridge.H+1)]
    t = np.minimum(time,len(values)-1)
    j = t.astype(int)
    a = (t-j)[:,None,None]
    return (1-a)*values[j]+a*values[np.minimum(j+1,len(values)-1)]


def restore(basis,ticks,n):
    t = np.where(ticks<n,ticks*LEAD/n,LEAD+(ticks-n))
    j = t.astype(int)
    a = (t-j)[None,:,None,None]
    return (1-a)*basis[:,j]+a*basis[:,np.minimum(j+1,basis.shape[1]-1)]


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.add(Path(__file__))
        rows = bridge.load(files)
        self.train = {r['id'] for r in rows}
        samples,_,_ = bridge.examples(rows,limits)
        normalized = []
        for i,(_,n,r,s,u) in enumerate(samples):
            z = codes(r,s,self.stride,np.arange(n))
            normalized.append(normalize(z,self.durations[i//8]))
        self.basis,self.variance = modes(np.stack(normalized).reshape(len(rows),8,-1,4,5))

    def effects_for(self,key):
        actor = super().actors(key)[1]
        ticks,base = map(np.stack,zip(*[(actor.t,actor.code),*actor.next]))
        return ticks,base,restore(self.basis,ticks,round(key[2]*60))

    def actors(self,key):
        ticks,base,dx = self.effects_for(key)
        return [Follow(self.stride,self.prior[0],base+delta,ticks)
                for delta in np.einsum('ab,btfj->atfj',WEIGHTS,dx)]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
