"""CL616. Transport the change between paired attempts via an optical body model."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from scripts.experimental import tt1065_rotary_transfer as body
from . import contact_retest as teacher, conditioned_reach as prior
from . import arrival_clock as camera
from .conditioned_reach import roster,worker,cuts,engine,digest

ROOT = Path('artifacts/cl616_repair_map')
ROLES = ('rolling','transport','joint','reverse','shuffle')
K = cuts.revise.K


def align(change,clock,query):
    n,d = change.shape
    # Keep the rate scale around the event. Accumulate missing early displacement.
    t = np.clip(np.arange(n+1)+clock-query,0.,n)
    lut = np.vstack([np.zeros(d),change.cumsum(0)])
    k = t.astype(int)
    values = lut[k]+(t-k)[:,None]*change[np.minimum(n-1,k)]
    out = np.diff(values,axis=0)
    out[:K] = 0.
    out[K:2*K] += values[K]/K
    return out


def tangent(arm,shift,limits,reference,u,key):
    stride,lo,hi = limits[:,:5]
    clock = key[2]*60
    stop = round(clock)
    assert 2*K<stop<len(u)
    target = np.array(reference[:5])
    for v in u[K:stop]:
        target = np.clip(target+stride*v,lo,hi)
    center = arm.pose(target)[0]
    jac = arm.tangent(target)
    rate = jac[:3]@(u[stop-3:stop].mean(0)*stride)*60
    incoming = key[3:6]
    sign = -1. if center[4]<0 else 1.
    delta = np.array([key[0],camera.PLANE,key[1]])-shift-center[:3]
    x = np.r_[delta/.05,sign*center[3:]/.22,rate/1.,incoming/1.5]
    return x,np.vstack((jac[:3],.18*sign*jac[3:]))


def remap(jac,task):
    return task@jac@np.linalg.inv(jac.T@jac+.04**2*np.eye(5))


def neighbors(x,good,corrections):
    a = np.sum((good-x)**2,axis=1)
    b = np.sum((corrections-x)**2,axis=1)
    idx = np.argsort(b,kind='stable')[:3]
    w = 1./(.02+b[idx])**2
    return idx,w/(w.sum()+1./(.02+a.min())**2)


class Bank:
    def __init__(self,files):
        files.update(Path(v.__file__) for v in (teacher,teacher.teacher,prior,camera,body,cuts,roster,cuts.revise))
        files.update((body.MODEL,engine.forecast.optics.gap.DATA,roster.ROOT/'results.json'))
        self.arm = body.Arm()
        self.shift = engine.load_shift()
        self.limits = engine.motor.Motor(False).limits
        self.train = worker.training(files)
        self.stride = self.limits[0,:5]
        held = {r['id'] for r in worker._read(roster.ROOT/'results.json')['rows']}
        self.good,self.repairs,self.change = [],[],[]
        for slot in range(4):
            found = {}
            for folder in (teacher.ROOT,teacher.teacher.ROOT):
                path = folder/f'case-{slot}.json.gz'
                files.add(path)
                data = worker._read(path)
                assert all(digest(k)==v for k,v in data['pins'].items())
                for row in data['rows']:
                    record = row['nominal']
                    if record.get('confirm')==[True]*5:
                        found[row['id'],row['leg']] = np.array(record['commands'])
            for _,p,t,j,r,_ in cuts.cases(slot,files):
                uid = p['card']['id']
                assert uid not in held
                u = cuts.command(self.train,p,t,r)
                x,jac = self.describe(p,t,r,u)
                if j<p['offers']-1:
                    self.good.append(x)
                elif (uid,j) in found:
                    dq = (found.pop((uid,j))-u)*self.stride
                    self.repairs.append(x)
                    self.change.append((dq,dq@jac.T,r['clock']))
            assert not found
        self.good,self.repairs = np.stack(self.good),np.stack(self.repairs)
        assert (len(self.good),len(self.repairs))==(69,9)
        self.order = np.random.default_rng(616).permutation(len(self.repairs))

    def describe(self,p,t,r,u):
        return tangent(self.arm,self.shift,self.limits,p['obs'][t+K][3],u,prior.key(r))

    def issue(self,p,t,r):
        u = cuts.command(self.train,p,t,r)
        x,jac = self.describe(p,t,r,u)
        idx,w = neighbors(x,self.good,self.repairs)
        def blend(which,k):
            return sum(a*align(self.change[i][k],self.change[i][2],r['clock']) for i,a in zip(which,w))
        delta = remap(jac,blend(idx,1))
        changes = np.stack([delta,blend(idx,0),-delta,remap(jac,blend(self.order[idx],1))])
        return np.concatenate([u[None],np.clip(u+changes/self.stride,-.8,.8)]),float(w.sum())


def run(slot):
    files = {Path(__file__)}
    bank = Bank(files)
    stream = iter(roster.cases(slot,files))
    def requests(*args):
        return next(stream)
    def commands(player,h,case):
        _,p,t,_,r,_ = case
        return bank.issue(p,t,r)[0]
    def save(path,d):
        assert next(stream,None) is None
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        worker._write(path,d)
    with patch.multiple(engine,source=roster,ROOT=ROOT,requests=requests,commands=commands,_write=save):
        engine.run(slot)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
