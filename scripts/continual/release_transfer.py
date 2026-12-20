"""CL668. Transport differences between demonstrated and predicted arm states."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import follow_motion as prior, paired_rosters as panel,servo_flow as practice
from .follow_motion import bridge,job,Follow,codes

ROOT = Path('artifacts/cl668_release_transfer')
DONORS = ('frozen','blind')
PHASES = (None,-2,0,2)
ROLES = ('rolling','untouched',*(f'{k}_{h}' for k in DONORS for h in PHASES))
CASES = (job.cuts.cases,panel.cases)


def selected(r,j):
    f = r['choice']['f']
    return j>0 and f[1]<1 and f[5]<0


def cases(slot,files):
    for source in CASES:
        for s,p,t,j,r,h in source(slot,files):
            if selected(r,j):
                yield s,p,t,j,r,h


def resample(x,t):
    t = np.clip(t,0,len(x)-1)
    j = t.astype(int)
    w = (t-j)[:,None,None]
    return (1.-w)*x[j]+w*x[np.minimum(j+1,len(x)-1)]


def donor(role,files,stride):
    folder = practice.ROOT/role
    index = practice.ROLES.index(role)
    path,check = folder/f'live-{index}.json.gz',folder/f'replay-{index}.json'
    files.update((path,check,Path(practice.__file__)))
    d,y = [job.worker._read(p) for p in (path,check)]
    assert all(job.digest(k)==v for z in (d,y) for k,v in z['pins'].items())
    (g,proof), = [(g,w) for g,w in zip(d['games'],y['proofs'],strict=True) if g['points'][-1]['card']['id']==3452]
    assert g['returns']==proof[-1]['count']['closing']>=2
    p, = g['points']
    r = g['requests'][1]
    begin,end = r['tick'],r['recovery']
    key = np.r_[r['choice']['f'],r['choice']['key']]
    q,ref = map(np.stack,zip(*[row[2:] for row in p['obs'][begin:end]]))
    u = np.array(p['actions'][begin:end])[:,:5]
    return key,codes(ref,bridge.history(q,u,ref,stride),stride,np.arange(len(q)))


class Readout(prior.Learned):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        files.update((Path(__file__),Path(panel.__file__)))
        self.donors = []
        for role in DONORS:
            key,data = donor(role,files,self.stride)
            ticks,values = self.predicted(key)
            sequence = np.arange(len(data))
            a = np.vstack((np.zeros((1,20)),values.reshape(len(ticks),-1)))
            estimated = np.stack([np.interp(sequence,np.r_[0,ticks],col) for col in a.T],axis=1)
            self.donors.append((round(key[2]*60),data,estimated.reshape(data.shape)))

    def predicted(self,key):
        actor = super().actors(key)[1]
        return tuple(map(np.stack,zip(*[(actor.t,actor.code),*actor.next])))

    def actors(self,key):
        n = round(key[2]*60)
        ticks,values = self.predicted(key)
        controls = [values]
        for count,data,base in self.donors:
            t = np.where(ticks<n,ticks*count/n,count+ticks-n)
            a,b = resample(data,t),resample(base,t)
            for h in PHASES:
                z = values.copy()
                z[:,:,3:] += a[:,:,3:]-b[:,:,3:]
                if h is not None:
                    z[:,:,2] += resample(data,t+h)[:,:,2]-b[:,:,2]
                controls.append(z)
        return [Follow(self.stride,self.prior[0],c,ticks) for c in controls]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout),patch.object(
            job.cuts,'cases',cases):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
