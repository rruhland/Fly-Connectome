"""CL643. Cross-fit a continuous preference on public departure differences."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import follow_motion as prior, paired_vision as history
from .follow_motion import bridge,job,times,Follow,interpolate,codes
from .paired_vision import _read,digest

ROOT = Path('artifacts/cl643_consequence_direction')
ROLES = ('rolling','untouched','positive','negative','shuffle','binary')


def credit(groups,dv,reward):
    # Magnitude cap prevents rare tracker errors from dominating the fit.
    x = dv/np.maximum(1.,np.linalg.norm(dv,axis=1,keepdims=True)/2.)
    score = np.zeros(len(x))
    for launch in np.unique(groups):
        use = groups!=launch
        w = np.linalg.solve(x[use].T@x[use]+np.eye(3),x[use].T@reward[use])
        score[~use] = x[~use]@w
    return score.clip(-1.,1.)


def evidence(rows):
    samples = []
    for i,r in enumerate(rows):
        a,b = r['samples'][:2]
        if a['velocity'] is not None and b['velocity'] is not None:
            samples.append((i,r['id'],b['branch'],np.subtract(a['velocity'],b['velocity']),
                            int(a['won'])-int(b['won'])))
    ids,groups,alt,dv,reward = map(np.array,zip(*samples))
    score = credit(groups,dv,reward)
    shuffled = np.random.default_rng(643).permutation(score)
    raw = np.stack((score,-score,shuffled,reward))
    weights = .6*raw/np.maximum(1.e-10,abs(raw).sum(1,keepdims=True))
    return ids,alt,weights,score,reward


def aligned(values,start,phase,extra):
    before = [interpolate(values,start,j/phase[-1]) for j in phase]
    after = [values[np.arange(len(start)),np.minimum(start+j-phase[-1],bridge.H)] for j in extra]
    return before+after


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        path = history.ROOT/'results.json'
        files.update((Path(__file__),path))
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        rows = bridge.load(files)
        for r,z in zip(rows,d['rows'],strict=True):
            assert (r['id'],r['leg'])==(z['id'],z['leg'])
        self.train = {r['id'] for r in rows}
        ids,alt,self.weights,_,_ = evidence(d['rows'])
        self.differences = self.effects[ids].copy()
        self.duration = self.durations[ids]
        samples,_,_ = bridge.examples(rows,limits)
        for effect,i,k in zip(self.differences,ids,alt,strict=True):
            _,n,r,s,u = samples[8*i+k]
            effect[:n] -= codes(r,s,self.stride,np.arange(n))
            effect[n:,0] -= (r[-1]-r[0])/self.stride
        self.ratio = self.keys[ids,2]

    def actors(self,key):
        n = round(key[2]*60)
        phase = times(n)
        extra = np.arange(n+4,bridge.H+4,4).clip(max=bridge.H)
        ticks = np.r_[phase,extra]
        basis = aligned(self.effects,self.durations,phase,extra)
        original = np.stack([bridge.effect(self.keys,z,key) for z in basis])
        dx = np.stack(aligned(self.differences,self.duration,phase,extra),axis=1)
        dx[:,:,1:] *= (self.ratio/key[2])[:,None,None,None]
        learned = np.einsum('ki,itdj->ktdj',self.weights,dx)
        return [Follow(self.stride,self.prior[0],values,ticks)
                for values in (original,*(original+learned))]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
