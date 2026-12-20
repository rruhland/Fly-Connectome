"""CL690. Transfer practiced effects across starting postures."""
from copy import copy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import expanded_effects as bank,path_correction as corrected,workspace_motor as wide
from .expanded_effects import prior,bridge,job,Follow

ROOT = Path('artifacts/cl690_posture_transfer')
MODES = ('relative','absolute','measured','shuffle')
ROLES = ('rolling','untouched','stable_only',*(k+'_'+m for k in ('path','workspace') for m in MODES))


def histories(files,limits):
    from scripts.experimental import tt1065_rotary_transfer as kine
    files.update((Path(__file__),Path(bank.__file__),bank.ROOT/'results.json',kine.MODEL))
    files.update(Path(m.__file__) for m in (corrected,corrected.job,corrected.fit,corrected.motor,
        corrected.motor.path,corrected.skill,wide,wide.drive.T,wide.prior.window,wide.stand,kine))
    paths,full,model,z,others,rng = corrected.prepare(files)
    np.testing.assert_array_equal(full[:,:5],limits)
    old,targets,cuts = wide.load(files)
    np.testing.assert_array_equal(old['index'],z['index'])
    arm = kine.Arm()
    arm.coef[:3,0] += wide.stand.DELTA
    for group,source in enumerate((corrected,wide)):
        for slot in range(4):
            d = corrected.job.checked(source.ROOT/f'trial-{slot}.npz',files)
            for j,i in enumerate(d['index']):
                ids = np.argwhere(d['outcome'][j].all(-1))
                if not len(ids):
                    continue
                h,k = ids[0]
                cut = cuts[tuple(z['index'][i])]
                initial,ref = cut['q'][:5],cut['ref'][:5]
                q = d['q'][j,h,k].copy()
                # Read the actual initial state. CL232 did not repair trace row zero.
                if group:
                    np.testing.assert_array_equal(q[0],initial)
                q[0] = initial
                assert np.isfinite(q).all() and np.max(np.abs(np.diff(q,axis=0)))<.15
                lead = z['lead'][i]
                n = lead+32
                if not group:
                    u,delta = corrected.programs(model,paths,full,np.r_[initial,ref],z['meta'][i],others[i],rng[i])
                    np.testing.assert_allclose(u[0,:,:n],z['commands'][i,:4,:n],rtol=0.,atol=1.e-10)
                    np.testing.assert_allclose(delta,d['change'][j],atol=1.e-12)
                    u = z['commands'][i,k,:n] if h==0 else u[h,k,:n]
                else:
                    u = wide.issue(targets[i,h,k][None],arm,lead,cut['ref'],full)[0]
                assert u.shape==(n,5) and np.max(np.abs(u))<=.80000001
                r = bridge.references(u,ref,limits)
                fx = z['forecast'][i]
                assert round(fx[2]*60)<n
                yield group,int(z['launch'][i]),int(i),np.r_[fx,0.],r,q[:n+1],u


def code(r,q,u,stride,measured):
    s = bridge.history(q,np.vstack((u,np.zeros(5))),r,stride)
    if measured:
        s[:,0] = 0.
    n = len(r)
    x = q if measured else r
    result = np.zeros((bridge.H+1,4,5))
    result[:n] = prior.codes(x,s,stride,np.arange(n))
    result[n:,0] = result[n-1,0]
    return result,x[0]


class Adapt:
    def __init__(self,model,ticks,values,origin,duration):
        self.model,self.ticks,self.values = model,ticks,values
        self.origin,self.duration = origin,duration

    def __call__(self,j,q,ref):
        if j==0:
            v = self.values.copy()
            if self.origin is not None:
                v[:,0] += np.minimum(1.,2*self.ticks/self.duration)[:,None]*(self.origin-ref)/self.model.stride
            self.actor = Follow(self.model.stride,self.model.prior[0],v,self.ticks)
        return self.actor(j,q,ref)


def readout(model,records,mode):
    m = copy(model)
    m.keys = np.stack([r[3] for r in records])
    m.effects,origins = map(np.stack,zip(*(code(*r[4:],m.stride,mode=='measured') for r in records)))
    if mode=='shuffle':
        m.keys = np.roll(m.keys,len(m.keys)//2,axis=0)
    m.durations = np.rint(60*m.keys[:,2]).astype(int)
    return m,origins


def recall(m,origins,key,mode):
    x = key.copy()
    x[-1] = 0.
    ticks,v = bank.states(prior.Learned.actors(m,x)[1])
    origin = None
    if mode!='relative':
        origin = bridge.effect(m.keys,origins[:,None],x)[0]
    return Adapt(m,ticks,v,origin,round(60*x[2]))


class Readout(bank.Readout):
    def __init__(self,files,limits):
        super().__init__(files,limits)
        data = list(histories(files,limits))
        self.train.update(r[1] for r in data)
        self.archives = []
        self.counts = []
        for g in (0,1):
            subset = sorted([r for r in data if r[0]==g],key=lambda r:r[2])
            self.counts.append(len(subset))
            self.archives.extend((*readout(self,subset,s),s) for s in MODES)

    def actors(self,key):
        return [prior.Learned.actors(m,key)[1] for m in (self,self.models[3])]+[
            recall(m,r,key,s) for m,r,s in self.archives]


def run(slot):
    with patch.multiple(job,ROOT=ROOT,ROLES=ROLES),patch.object(bridge,'Bank',Readout):
        job.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
