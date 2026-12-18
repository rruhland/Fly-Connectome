"""CL587. Learn a directional movement contrast at fixed donor posture."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import paired_rosters as roster,motion_attention as motor,motion_attention_fit as fit
from .paired_rosters import worker,cuts,digest
from .late_axis import native as engine

ROOT = Path('artifacts/cl587_intention_contrast')
ROLES = ('rolling','paired','dense','shuffled')


def slope(keys,values):
    # First example is factual. Align every augmented label to its timeframe.
    x = (keys-keys[0])/np.r_[fit.SIGMA,1.]
    y = motor.align(values,keys[:,2],keys[0,2])
    design = np.column_stack([np.ones(len(x)),x])
    ridge = np.diag([0.]+[1.]*7)
    w = np.linalg.solve(design.T@design+ridge,design.T)[-1]
    return np.einsum('i,ijk->jk',w,y-y[0])


class Bank:
    def __init__(self,files):
        files.update(Path(m.__file__) for m in (fit,motor,roster,cuts,cuts.revise,worker))
        ids,k,u = fit.load(files)
        for panel,_ in roster.PANELS:
            files.add(panel.ALLOCATION)
            assert not set(ids[:,0])&set(map(int,worker._read(panel.ALLOCATION)['deck']['fingerprints']))
        indices = ids.reshape(-1,16,3)
        assert (indices[:,:,:2]==indices[:,:1,:2]).all() and (indices[:,:,2]==np.arange(16)).all()
        self.dense = k,u
        self.train = k[::16],u[::16]
        self.slope = np.stack([slope(k[i:i+16],u[i:i+16]) for i in range(0,len(k),16)])
        perm = np.random.default_rng(587).permutation(len(self.slope))
        self.other = np.stack([motor.align(self.slope[j:j+1],self.train[0][j:j+1,2],self.train[0][i,2])[0]
                               for i,j in enumerate(perm)])
        self.neutral = self.train[0].copy()
        self.neutral[:,-1] = 0.

    def read(self,key):
        k,u = self.train
        effect = (key[-1]-k[:,-1])[:,None,None]
        q = np.r_[key[:-1],0.]
        def paired(s):
            return motor.recall(self.neutral,u+effect*s,q,'small')
        return np.stack([paired(self.slope),motor.recall(*self.dense,key,'small'),paired(self.other)])

    def issue(self,p,t,r):
        baseline = roster.command(self.train,p,t,r)
        key = np.r_[r['choice']['f'],r['choice']['key']]
        u = self.read(key)
        rev = r['revision']
        if rev['length']<=4:
            delta = rev['gain']*rev['weight']*np.asarray(rev['delta'])
            if np.any(delta) and key[2]+delta[2]>0:
                after = self.read(np.r_[key[:6]+delta,key[6]])
                n = cuts.revise.K
                after[:,n:2*n] += (after[:,:n]-u[:,:n]).mean(1,keepdims=True)
                after[:,:n] = u[:,:n]
                u = np.clip(after,-.8,.8)
        return np.concatenate([baseline[None],u])


def run(slot):
    files = {Path(__file__)}
    bank = Bank(files)
    data = iter(roster.cases(slot,files))
    def requests(*args):
        return next(data)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return bank.issue(p,t,r)
    def save(path,d):
        assert next(data,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=roster,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
