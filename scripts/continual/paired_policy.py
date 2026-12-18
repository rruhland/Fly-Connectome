"""CL547. Learn joint feedback by contrasting reward under paired interventions."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import feedback_forks as trial, offer_capture as practice
from .feedback_forks import engine, inverse, worker, digest

ROOT = Path('artifacts/cl547_paired_policy')
ROLES = ('rolling','baseline','paired','reverse','shuffled')
D = 15


def perturb(slot,k):
    return np.random.default_rng([547,slot,k]).choice([-1.,1.],size=(2,D))


def fit(x,y):
    # Ridge on the signed reward advantage. Constrain the entire update to
    # one probe's weight-space radius, independent of the number of draws.
    gram = 32.*np.eye(D)
    rhs = np.zeros(D)
    for direction, advantage in zip(x,y,strict=True):
        gram += np.outer(direction,direction)
        rhs += direction*advantage
    w = np.linalg.solve(gram,rhs)
    return w/max(np.linalg.norm(w)/np.sqrt(D),.10)


def correction(w,rate,error):
    bias,motion,track = w.reshape(3,5)
    return np.clip(rate+.018*bias+.065*motion*rate+.027*track*np.clip(error,-1.,1.),-.8,.8)


def policy(arm,model,h,sign,w):
    p = inverse.Player(arm,'frozen',model)
    p.cue(h,sign)
    def step(j,q,r):
        u = p.command(None,q,r)
        if p.clock-j<=-2.:
            return u
        return correction(w,u,(q-r)/model.stride)
    return step


def train(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body, tt2160_deep_contact as view
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,long.C.L.F.CPP,engine.motor.BANK,
             inverse.fast.ensemble.job.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (trial,practice,engine,engine.access,engine.access.stand,
        engine.motor,engine.native,engine.native.advance,engine.native.advance.a,inverse,inverse.skill,
        inverse.fast,inverse.fast.ensemble,inverse.fast.policy,body,t,long,long.C,long.C.B,
        long.C.L.F,long.P.cache,long.P.E,view))
    arm = body.Arm()
    model,ids,_ = inverse.train(files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(arena):
            for s,p,tick,j,r,h in practice.cases(slot,files):
                assert not s['received'] and not s['latch'] and p['card']['id'] in ids
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                x = perturb(slot,len(rows))
                actors = [policy(arm,model,h,r['sign'],w) for w in np.vstack((np.zeros(D),x,-x))]
                result,u,q,steps = trial.evaluate(long,sim,arena,cut,actors)
                rows.append(dict(id=p['card']['id'],leg=j,steps=steps,x=x.tolist(),
                            awards=result['legal'].tolist(),u=u.tolist(),q=q.tolist()))
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'train-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
          pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))
    print(slot,len(rows),flush=True)


def weights(files):
    x,y,ids = [],[],set()
    for i in range(4):
        path = ROOT/f'train-{i}.json.gz'
        files.add(path)
        d = worker._read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        for j,r in enumerate(d['rows']):
            ids.add(r['id'])
            np.testing.assert_array_equal(perturb(i,j),r['x'])
            a = np.asarray(r['awards'],float)
            x.extend(r['x'])
            y.extend(a[1:3]-a[3:])
    x,y = np.array(x), np.array(y)
    count = np.count_nonzero(y)
    assert len(y)==140
    print('informative',count,flush=True)
    if count<10:
        raise RuntimeError('Insufficient contrast')
    w = fit(x,y)
    return np.stack([np.zeros(D),w,-w,fit(x,np.random.default_rng(547).permutation(y))]),ids


class Bank:
    def __init__(self,arm,files):
        self.arm = arm
        files.update([Path(__file__),engine.motor.BANK,inverse.fast.ensemble.job.forecast.optics.gap.DATA])
        self.train = worker.training(files)
        self.model,self.ids,_ = inverse.train(files)
        self.w,ids = weights(files)
        assert ids==self.ids

    def policies(self,key,h,tape):
        return [lambda j,q,r:tape[j]]+[policy(self.arm,self.model,h,int(key[-1]),w) for w in self.w]


if __name__=='__main__':
    i = int(sys.argv[1])
    if i<4:
        train(i)
    else:
        with patch.multiple(trial,Bank=Bank,ROOT=ROOT):
            trial.run(i-4)
