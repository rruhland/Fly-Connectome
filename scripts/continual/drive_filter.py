"""CL617. Each movement supplies evidence about how commands reach the body."""
from pathlib import Path
from time import perf_counter_ns,process_time
import sys
import os
import numpy as np
from . import feedback_forks as trial,actuator_lead as source
from .feedback_forks import worker,cuts,engine,digest

ROOT = Path('artifacts/cl617_drive_filter')
ROLES = ('original','unchanged','carry','reset','uniform','informed')
GRID = np.arange(12,29)/20
UNIT = 2*np.pi/4096
K = cuts.revise.K


def encoder(q):
    return np.rint(np.array(q)/UNIT)*UNIT


def calibration(files):
    files.update((Path(__file__),Path(source.__file__),source.DATA,source.FIT,cuts.ROOT/'results.json'))
    ids = worker._read(source.FIT)['launches']
    assert not set(ids)&{r['id'] for r in worker._read(cuts.ROOT/'results.json')['rows']}
    samples = []
    for g in worker._read(source.DATA)['games']:
        if g['points'][0]['card']['id'] in ids:
            for p in g['points']:
                q,ref = np.asarray([o[2:4] for o in p['obs']]).transpose(1,0,2)
                samples.append(ref[1:]-encoder(q[1:]))
    errors = np.vstack(samples)
    bias = np.median(errors,axis=0)
    scale = np.maximum(.003,np.percentile(np.abs(errors-bias),75,axis=0))
    return bias,scale


def stream(slot,n):
    a,b = (.78,1.22) if slot%2==0 else (1.22,.78)
    for block,(ids,strength) in enumerate(zip(np.array_split(np.arange(n),5),(1.,a,b,a,1.),strict=True)):
        for pos in range(len(ids)):
            yield block,pos,strength


def prior():
    w = np.ones(len(GRID))
    w[GRID==1] = len(w)
    return w/w.sum()


class Filter:
    def __init__(self,limits,cal,ref,memory):
        self.stride,self.lo,self.hi = limits[:,:5]
        self.bias,self.scale = cal
        self.target = np.array(ref[:5])
        self.refs = np.tile(self.target,(len(GRID),1))
        self.weights = .8*memory+.2*prior()
        self.fresh = True
        self.estimates = []

    def act(self,q,intended):
        if not self.fresh:
            e = (self.refs-encoder(q)-self.bias)/self.scale
            likelihood = -np.log1p(e*e).sum(axis=1)
            self.weights *= np.exp(likelihood-likelihood.max())
            self.weights /= self.weights.sum()
        self.fresh = False
        ix = self.weights.argmax()
        gain = GRID[ix]
        self.estimates.append(float(gain))
        # Cancel accumulated reference error using the current hypothesis.
        error = (self.target-self.refs[ix])/self.stride
        sent = np.clip((intended+error)/gain,-.8,.8)
        self.target = np.clip(self.target+self.stride*intended,self.lo,self.hi)
        delivered = np.clip(GRID[:,None]*sent,-.8,.8)
        self.refs = np.clip(self.refs+self.stride*delivered,self.lo,self.hi)
        return sent


class Attempt:
    def __init__(self,role,tape,limits,cal,ref,memory,strength):
        self.role,self.tape = role,tape
        self.strength = strength
        self.elapsed,self.sent = [],[]
        if role=='uniform':
            cal = np.zeros(5),np.full(5,.012)
        self.filter = Filter(limits,cal,ref,prior() if role=='reset' else memory[role])

    def __call__(self,t,q,unused):
        u = self.tape[t]
        if t<K or self.role=='original':
            return u
        if self.role=='informed':
            x = np.clip(u/self.strength,-.8,.8)
        elif self.role=='unchanged':
            x = u
        else:
            start = perf_counter_ns()
            x = self.filter.act(q,u)
            self.elapsed.append(perf_counter_ns()-start)
        self.sent.append(x.tolist())
        return np.clip(self.strength*x,-.8,.8)


def prepare(files):
    cal = calibration(files)
    return cal,worker.training(files),{k:prior() for k in ROLES}


def attempts(prepared,p,t,r,limits,strength):
    cal,train,memory = prepared
    tape = cuts.command(train,p,t,r)
    return [Attempt(k,tape,limits,cal,p['obs'][t+K][3],memory,strength) for k in ROLES]


def finish(actors,memory):
    for a in actors:
        memory[a.role] = a.filter.weights.copy()
    return [dict(sent=a.sent,estimates=a.filter.estimates,elapsed=a.elapsed) for a in actors]


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',long.C.L.F.CPP}
    files.update(Path(o.__file__) for o in (trial,cuts,worker,cuts.revise,cuts.live,engine,engine.access,
        engine.access.stand,engine.native,engine.native.advance,engine.native.advance.a,
        t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    prepared = prepare(files)
    cases = list(cuts.cases(slot,files))
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for case,(block,pos,strength) in zip(cases,stream(slot,len(cases)),strict=True):
                s,p,tick,j,r,h = case
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                actors = attempts(prepared,p,tick,r,hand.limits,strength)
                out,u,q,steps = trial.evaluate(long,sim,arena,cut,actors)
                assert min(steps)>K+2 and np.all(u[:,:K]==u[0,:K])
                np.testing.assert_array_equal(q[:,:K+1],np.broadcast_to(q[0,:K+1],q[:,:K+1].shape))
                np.testing.assert_allclose(q[0,:K+1],np.array([v[2] for v in p['obs'][tick:tick+K+1]]),
                                           atol=1.e-10,rtol=0.)
                side = engine.half_table.outcome(out['legal'],out['landing'])
                hit = out['approach'][:,18]==1
                engine.check(p,j,dict(side=int(side[0]),hit=bool(hit[0])))
                rows.append(dict(id=p['card']['id'],leg=j,steps=steps,block=block,pos=pos,strength=strength,
                    side=side.tolist(),hit=hit.tolist(),u=u.tolist(),q=q.tolist(),logs=finish(actors,prepared[2])))
                print(slot,len(rows),flush=True)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
