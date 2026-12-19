"""CL621. Retrieve joint-response associations using partially observed movements."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import sys
import numpy as np
from . import drive_filter as base,paired_rosters as test
from .drive_filter import GRID,K,cuts,engine,worker,digest,trial

ROOT = Path('artifacts/cl621_joint_recall')
ROLES = ('original','uncompensated','independent','recall','swapped','ab','cb','informed')
MASK = 8


def profiles(slot):
    pattern = np.array([-1,1,-1,1,-1])
    if slot%2:
        pattern[1:4] *= -1
    return 1.+.35*pattern,1.-.35*pattern,np.ones(5)


def settings(slot,i):
    a,c,_ = profiles(slot)
    if (i+slot//2)%2:
        a,c = c,a
    other = a.copy()
    other[1:4] = c[1:4]
    return a,other


def histories(bank):
    a,c,b = bank
    left,right = a.copy(),c.copy()
    left[:,1:4] = c[:,1:4]
    right[:,1:4] = a[:,1:4]
    return dict(recall=(a,c,b),swapped=(left,right,b),ab=(a,b),cb=(c,b))


def posterior(priors,likelihood):
    """Marginalize over past contexts. Each row of the grid is a candidate strength."""
    joint = priors*likelihood
    evidence = joint.sum(axis=1,keepdims=True)
    mass = evidence.prod(axis=2,keepdims=True)
    return ((joint/evidence)*(mass/mass.sum())).sum(axis=0)


class Memory:
    def __init__(self,limits,ref,bank):
        self.stride,self.lo,self.hi = limits[:,:5]
        self.target = np.array(ref[:5])
        self.refs = np.tile(self.target,(len(GRID),1))
        self.broad = np.tile(base.prior()[:,None],(1,5))
        self.priors = np.stack([self.broad]+[.90*x+.10*self.broad for x in bank])
        self.likelihood = np.ones_like(self.broad)
        self.last = None

    def act(self,q,intended):
        z = base.encoder(q)
        if self.last is not None:
            visible = np.isfinite(z)&np.isfinite(self.last)
            error = (z-self.last-np.clip(self.refs-self.last,-.045,.045))/.006
            self.likelihood[:,visible] /= 1.+error[:,visible]**2
            self.likelihood /= self.likelihood.max(0)
        self.last = z
        prob = posterior(self.priors,self.likelihood)
        if np.any(np.ptp(self.likelihood,axis=0)>0.):
            gain = GRID[prob.argmax(0)]
        else:
            gain = np.ones(5)
        center = (self.refs*prob).sum(0)
        sent = np.clip((intended+(self.target-center)/self.stride)/gain,-.8,.8)
        self.refs = np.clip(self.refs+self.stride*np.clip(GRID[:,None]*sent,-.8,.8),self.lo,self.hi)
        self.target = np.clip(self.target+self.stride*intended,self.lo,self.hi)
        return sent,gain

    def write(self):
        return self.likelihood/self.likelihood.sum(0)


class Actor:
    """Simulation applies strength externally to what Memory.act issues."""
    def __init__(self,role,tape,limits,ref,strength,history=()):
        self.role,self.tape,self.strength = role,tape,strength
        self.reader = Memory(limits,ref,history)
        self.log = []
        self.elapsed = []

    def __call__(self,t,q,unused):
        u = self.tape[t]
        if t<K or self.role=='original':
            return u
        if self.role=='informed':
            gain = self.strength
            sent = np.clip(u/gain,-.8,.8)
        elif self.role=='uncompensated':
            gain,sent = np.ones(5),u
        else:
            visible = np.array(q,dtype=float)
            if self.role!='practice' and t<K+MASK:
                visible[1:4] = np.nan
            before = perf_counter_ns()
            sent,gain = self.reader.act(visible,u)
            self.elapsed.append(perf_counter_ns()-before)
        self.log.append([sent.tolist(),gain.tolist()])
        return np.clip(sent*self.strength,-.8,.8)


def cases(slot,files):
    for source,n in ((cuts,3),(test,12)):
        count = 0
        for case in source.cases(slot,files):
            if case[3]==0:
                yield source is cuts,count,case
                count += 1
                if count==n:
                    break
        assert count==n


def actors(slot,practice,index,case,train,limits,bank):
    _,p,t,_,r,_ = case
    tape = cuts.command(train,p,t,r)
    ref = p['obs'][t+K][3]
    if practice:
        return [Actor('practice',tape,limits,ref,profiles(slot)[index])]
    links = histories(bank)
    return [Actor(k,tape,limits,ref,g,links.get(k,())) for g in settings(slot,index) for k in ROLES]


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',long.C.L.F.CPP,Path(__file__),test.ROOT/'results.json',cuts.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (trial,cuts,worker,cuts.revise,base,test,cuts.live,engine,engine.access,
        engine.access.stand,engine.native,engine.native.advance,engine.native.advance.a,
        t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    train = worker.training(files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows,bank = [],[]
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for practice,index,case in cases(slot,files):
                s,p,tick,j,r,h = case
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                controllers = actors(slot,practice,index,case,train,hand.limits,bank)
                out,u,q,steps = trial.evaluate(long,sim,arena,cut,controllers)
                assert min(steps)>K+MASK and np.all(u[:,:K]==u[0,:K])
                np.testing.assert_array_equal(q[:,:K+1],np.broadcast_to(q[0,:K+1],q[:,:K+1].shape))
                np.testing.assert_allclose(q[0,:K+1],np.array([v[2] for v in p['obs'][tick:tick+K+1]]),
                                           atol=1.e-10,rtol=0.)
                side = engine.half_table.outcome(out['legal'],out['landing'])
                hit = out['approach'][:,18]==1
                if practice:
                    bank.append(controllers[0].reader.write())
                else:
                    engine.check(p,j,dict(side=int(side[0]),hit=bool(hit[0])))
                rows.append(dict(id=p['card']['id'],index=index,steps=steps,practice=practice,
                    side=side.tolist(),hit=hit.tolist(),u=u.tolist(),q=q.tolist(),
                    logs=[a.log for a in controllers],elapsed=[a.elapsed for a in controllers]))
                print(slot,len(rows),flush=True)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
