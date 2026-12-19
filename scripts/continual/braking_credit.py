"""CL632. Probe joint feedback by changing a velocity-dependent reference offset."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import block_credit as previous
from .block_credit import cuts,worker,digest,engine,fork,test

ROOT = Path('artifacts/cl632_braking_credit')
K = cuts.revise.K


def population():
    # Comparable norm for mixed and single-joint changes. Fixed across inputs.
    mix = np.random.default_rng(632).choice([-1.,1.],size=(5,5))/np.sqrt(5.)
    b = 1.25*np.vstack([np.eye(5),mix])
    assert len(np.unique(np.vstack((b,-b)),axis=0))==2*len(b)
    return np.vstack([np.zeros(5),b,-b])


class Actor:
    def __init__(self,tape,coef,limits):
        self.tape,self.coef = tape,coef
        self.stride,self.lo,self.hi = limits[:,:5]
        self.lag = np.zeros((2,5))

    def __call__(self,t,q,ref):
        u = self.tape[t]
        prev = self.lag[t%2].copy()
        self.lag[t%2] = q
        if t<K or not self.coef.any():
            return u
        z = np.tanh((q-prev)/(2.*self.stride))
        if t==K:
            self.initial = z
            self.last = np.zeros(5)
            self.base = ref.copy()
        self.base = np.clip(self.base+self.stride*u,self.lo,self.hi)
        delta = self.coef*(z-self.initial)
        # Preserve the actual command exactly whenever the offset is unchanged.
        request = np.clip(u+(delta-self.last),-.8,.8)
        reached = np.clip(ref+self.stride*request,self.lo,self.hi)
        self.last = np.where(self.coef==0.,0.,(reached-self.base)/self.stride)
        return request


def decisions(slot,files,hand,long,train,practice):
    for s,p,tick,j,r,h in (cuts if practice else test).cases(slot,files):
        assert not s['received'] and not s['latch']
        args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
        cut = long.P.cache._Cut(s['state'],False,args)
        key = np.r_[r['choice']['f'],r['choice']['key']]
        tape = cuts.command(train,p,tick,r)
        info = dict(slot=slot,game=int(s['index'][0]),id=p['card']['id'],leg=j,key=key.tolist())
        yield cut,key,tape,info,p


def exercise(t,env,cut,tape,coef,limits,info,p,practice):
    def actors():
        return [Actor(tape,b,limits) for b in coef]
    out,u,q,steps = fork.evaluate(*env,cut,actors())
    side = engine.half_table.outcome(out['legal'],out['landing'])
    hit = out['approach'][:,18]==1
    engine.check(p,info['leg'],dict(side=int(side[0]),hit=bool(hit[0])))
    assert min(steps)>K and (q[:,:K+1]==q[0,:K+1]).all()
    awards = np.zeros((len(coef),3),bool)
    awards[:,0] = out['legal']
    idx = np.flatnonzero(awards[:,0]) if not practice or not awards[0,0] else []
    if len(idx):
        for k,dz in enumerate((-.001,.001),1):
            changed = t.A.shifted(env[2],cut,dz)
            others = actors()
            proof,*_ = fork.evaluate(*env,changed,[others[i] for i in idx])
            awards[idx,k] = proof['legal']
    return dict(**info,awards=awards.tolist(),steps=steps,side=side.tolist(),hit=hit.tolist(),
                u=u.tolist(),q=q.tolist(),coef=coef.tolist())


def run(slot,policy=None):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    practice = policy is None
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (previous,test,cuts,cuts.recorder,worker,cuts.revise,cuts.live,
        fork,engine,engine.access,engine.access.stand,engine.motor,engine.motor.cam,engine.motor.path,
        engine.native,engine.native.advance,engine.native.advance.a,engine.half_table,
        body,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    train = worker.training(files)
    model = None if practice else policy(files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for cut,key,tape,info,p in decisions(slot,files,hand,long,train,practice):
                coef = population() if practice else model(key)
                r = exercise(t,(long,sim,arena),cut,tape,coef,hand.limits,info,p,practice)
                rows.append(r)
                print(slot,len(rows),r['side'][0],sum(all(a) for a in r['awards']),flush=True)
    finally:
        arena.close()
        stock.close()
    name = 'training' if practice else 'case'
    worker._write(ROOT/f'{name}-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
