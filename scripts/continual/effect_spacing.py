"""CL639. Compare forecasted effects with separate, offline teacher diagnoses."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import bridge_trials as job
from .bridge_trials import bridge,cuts,digest,worker

ROOT = Path('artifacts/cl639_effect_spacing')
ROLES = ('rolling','single','short','teacher_single','teacher_short')
ORIGINAL = job.ROOT
Bank = bridge.Bank


def times(t):
    return np.rint(np.linspace(0,t,1+(t+3)//4)[1:]).astype(int)


def codes(r,s,stride,ticks):
    return np.concatenate((((r[ticks]-r[0])/stride)[:,None],s[ticks,:3]),axis=1)


def interpolate(effects,durations,fraction):
    x = fraction*durations
    j = np.floor(x).astype(int)
    a = (x-j)[:,None,None]
    i = np.arange(len(x))
    return (1.-a)*effects[i,j]+a*effects[i,np.minimum(j+1,durations)]


class Follow(bridge.Actor):
    def __init__(self,stride,coef,values,ticks):
        super().__init__(stride,coef,values[0],ticks[0])
        self.next = iter(zip(ticks[1:],values[1:],strict=True))
        self.end = ticks[-1]

    def __call__(self,j,q,ref):
        if j==0:
            self.initial = ref.copy()
        if j==self.t and j<self.end:
            self.t,self.code = next(self.next)
            self.target = self.initial+self.stride*self.code[0]
        return super().__call__(j,q,ref)


class Diagnosis(Bank):
    def __init__(self,files,limits,slot):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(job.__file__),ORIGINAL/'results.json'))
        self.durations = np.rint(self.keys[:,2]*60).astype(int)
        self.effects = np.zeros((len(self.keys),bridge.H+1,4,5))
        samples,_,_ = bridge.examples(bridge.load(files),limits)
        for i,(_,_,r,s,u) in enumerate(samples[5::8]):
            n = self.durations[i]+1
            self.effects[i,:n] = codes(r,s,self.stride,np.arange(n))
        np.testing.assert_array_equal(interpolate(self.effects,self.durations,1.),self.values)
        path = ORIGINAL/f'case-{slot}.json.gz'
        files.add(path)
        data = worker._read(path)
        assert all(digest(k)==v for k,v in data['pins'].items())
        self.offline = {}
        for row,case in zip(data['rows'],cuts.cases(slot,files),strict=True):
            s,p,t,j,req,h = case
            assert (p['card']['id'],j)==(row['id'],row['leg'])
            k = tuple(row['key'])
            assert k not in self.offline
            n = round(k[2]*60)
            assert n<row['steps'][0]
            u = np.array(row['u'][0][:n+1])
            q = np.array(row['q'][0][:n+1])
            r = bridge.references(u[:-1],s['ref'][:5],limits)
            self.offline[k] = codes(r,bridge.history(q,u,r,self.stride),self.stride,times(n))

    def actors(self,key):
        n = round(key[2]*60)
        ticks = times(n)
        bank = [interpolate(self.effects,self.durations,j/n) for j in ticks]
        predicted = np.stack([bridge.effect(self.keys,a,key) for a in bank])
        teacher = self.offline[tuple(key)]
        return [Follow(self.stride,self.full,v[-k:],ticks[-k:])
                for v in (predicted,teacher) for k in (1,len(ticks))]


def run(slot):
    def model(files,limits):
        return Diagnosis(files,limits,slot)
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',model):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))
