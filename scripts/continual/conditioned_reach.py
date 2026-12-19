"""CL597. Empirical covariance of joint rates conditioned on learned shortfall."""
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import paired_rosters as roster,motion_attention as motor,signed_gap as gap
from .paired_rosters import worker,cuts,digest
from .late_axis import native as engine

ROOT = Path('artifacts/cl597_conditioned_reach')
ROLES = ('rolling','conditioned','isotropic','reverse','shuffled')
START = cuts.revise.K


def key(r):
    c = r['choice']
    q = np.r_[c['f'],c['key']]
    rev = r['revision']
    if rev['length']<=4:
        delta = rev['gain']*rev['weight']*np.asarray(rev['delta'])
        if q[2]+delta[2]>0:
            q[:6] += delta
    return q


def predict(keys,labels,q):
    dx = (keys-q)/motor.SCALE
    cost = np.sum(dx*dx,axis=1)
    idx = np.argsort(cost,kind='stable')[:32]
    w = np.exp(-.5*(cost[idx]-cost[idx[0]])/max(.2,cost[idx[7]]*.5))
    design = np.column_stack([np.ones(len(idx)),dx[idx]])
    gram = design.T@(w[:,None]*design)+np.diag([0.]+[.08]*keys.shape[1])
    w *= design@np.linalg.solve(gram,np.eye(len(gram))[0])
    return (w/w.sum())@labels[idx]


def condition(tapes,stride,tangent,end,errors):
    # Measure the correlation of each future joint rate with the integrated
    # change in tool pose up to the predicted encounter.
    d = tapes-tapes.mean(0)
    d[:,:START] = 0.
    sigma = np.array([.035]*3+[.10]*3)
    h = (d[:,:end].sum(1)*stride)@tangent.T
    gram = h.T@h + (len(d)-1)*np.diag(sigma**2)
    target = np.column_stack([errors,np.zeros_like(errors)])
    weights = h@np.linalg.solve(gram,target.T)
    change = np.einsum('ij,itk->jtk',weights,d)
    # Match the trace of the rate covariance on the same command entries.
    var = np.square(d[:,START:]).sum()/((len(d)-1)*d[0,START:].size)
    a = tangent*stride
    iso = np.zeros_like(d[0])
    iso[START:end] = var*a.T@np.linalg.solve(var*(end-START)*(a@a.T)+np.diag(sigma**2),target[0])
    return np.stack((change[0],iso,-change[0],change[1]))


class Bank:
    def __init__(self,files):
        from scripts.experimental import tt1065_rotary_transfer as body
        files.update(Path(m.__file__) for m in (motor,roster,cuts,cuts.revise,worker,gap,
                     gap.optical,gap.optical.pass_check,body))
        files.update([gap.DATA,body.MODEL,roster.ROOT/'results.json'])
        self.arm = body.Arm()
        self.limits = engine.motor.Motor(False).limits
        self.train = worker.training(files)
        held = {v['id'] for v in worker._read(roster.ROOT/'results.json')['rows']}
        with np.load(gap.DATA) as z:
            shift = z['shift']
        keys,errors,wins = [],[],[]
        for slot in range(4):
            for _,p,saved in cuts.points(slot,files):
                assert p['card']['id'] not in held
                for t,(j,r) in saved.items():
                    if t!=r['tick']:
                        continue
                    ticks = [dict(x=o[1],q=o[2]) for o in p['obs'][t:t+55]]
                    result = gap.measure(ticks,self.arm,shift)
                    if not np.isfinite(result).all():
                        continue
                    keys.append(key(r))
                    errors.append(result[1:4])
                    wins.append(j<p['offers']-1)
        self.keys = np.stack(keys)
        y = np.stack(errors)
        y -= np.median(y[wins],axis=0)
        self.values = np.column_stack([y,np.random.default_rng(597).permutation(y)])

    def issue(self,p,t,r):
        u = roster.command(self.train,p,t,r)
        q = key(r)
        end = int(np.clip(round(q[2]*60),START+1,len(u)))
        target = np.array(p['obs'][t][3][:5])
        stride,lo,hi = self.limits[:,:5]
        for a in u[:end]:
            target = np.clip(target+stride*a,lo,hi)
        k,y = self.train
        near = np.argsort(np.square((k-q)/motor.SCALE).sum(1),kind='stable')[:32]
        tapes = motor.align(y[near],k[near,2],q[2])
        errors = predict(self.keys,self.values,q).reshape(2,3)
        diff = condition(tapes,stride,self.arm.tangent(target),end,errors)
        assert not diff[:,:START].any()
        return np.concatenate([u[None],np.clip(u+diff,-.8,.8)])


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
