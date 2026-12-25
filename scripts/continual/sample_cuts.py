"""CL1063. Same opportunities, two independent sources of causal body evidence."""
from pathlib import Path
import os
import sys
from time import process_time
import numpy as np

from . import opening_sample as sample
from .opening_sample import live,source,worker,digest,PITCH
from .body_crossover import K

ROOT = Path('artifacts/cl1063_sample_cuts')
ROLES = ('bounce','bank','sample','current','wrong','matched')


class Control:
    def __init__(self,role,limits,ref,commands,seeds,obs):
        reader = self.reader = live.Reader(limits,seeds)
        reader.begin()
        if obs is not None:
            reader.likelihood = sample.evidence(limits,*obs)
        reader.start(ref)
        self.target = np.array(ref)
        self.limits = limits[:,:5]
        self.commands = commands
        self.log = []

    def step(self,t,q):
        u = self.commands[t]
        if t<K:
            return u
        sent,gain,_ = self.reader.act(q,self.target,u)
        stride,lo,hi = self.limits
        self.target = np.clip(self.target+stride*u,lo,hi)
        self.log.append([sent.tolist(),gain.tolist()])
        return sent


def build(slot,files):
    files.update((Path(__file__),Path(sample.__file__),Path(source.__file__),Path(live.__file__),
                  sample.ROOT/'results.json',live.ROOT/'results.json'))
    seeds = live.lessons(files)
    samples = sample.samples(files)
    def new(index,k,limits,ref,cmd):
        trace = samples[index%len(samples)]
        history = seeds if k in ('bounce','bank','wrong') else []
        if k=='matched':
            history = [seeds[slot]]
        obs = None
        if k in ('bounce','sample','wrong'):
            order = slot^2 if k=='wrong' else slot
            obs = trace['ref'],trace['u'],trace['q'][order]
        return Control(k,limits,ref,cmd,history,obs)
    return new


def run(slot):
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md'}
    files.update(map(Path,worker._read(source.ROOT/'results.json')['pins']))
    new = build(slot,files)
    arena,hand,sim,stock,guard = source.engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for practice,i,c in source.panel.cases(slot,files):
                if practice:
                    continue
                s,p,tick,j,_,_ = c
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                ref = p['obs'][tick+K][3]
                idx = int(s['index'][0])
                actors = [new(idx,k,hand.limits,ref,source.tape(c)) for k in ROLES]
                policies = [source.harness(a,source.strength(slot)) for a in actors]
                out,u,q,steps = source.trial.evaluate(long,sim,arena,cut,policies)
                assert min(steps)>K+8
                side = source.engine.half_table.outcome(out['legal'],out['landing'])
                rows.append(dict(id=p['card']['id'],index=i,leg=j,game=idx,steps=steps,side=side.tolist(),
                                 u=u.tolist(),q=q.tolist(),logs=[a.log for a in actors]))
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
