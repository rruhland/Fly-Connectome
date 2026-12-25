"""CL1061. Independent native samples of short prior movements."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np

from . import body_games as live,unfamiliar_settling as drops
from .body_games import ORDER,source,worker,digest,Reader,GRID,PITCH
from .body_crossover import engine,cuts,trial
from .joint_recall import posterior

ROOT = Path('artifacts/cl1061_opening_sample')
N = 8


def commands(slot,limits,files):
    p = drops.path(slot)
    files.add(p)
    for r in worker._read(p)[:10]:
        assert r['role']=='nearest'
        delta = np.diff([t['issued'][PITCH] for t in r['trace']],axis=0)
        active, = np.nonzero((delta!=0).any(axis=1))
        if len(active):
            u = np.zeros((trial.H,5))
            u[:N:2,PITCH] = np.deg2rad(delta[active[0]:active[0]+N//2])/limits[0,PITCH]
            yield r['seed'],u


def run(slot):
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),source.ROOT/'results.json'}
    files.update(map(Path,worker._read(source.ROOT/'results.json')['pins']))
    files.update(Path(m.__file__) for m in (source,drops,live))
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            source_cases = [c for c in cuts.cases(slot,files) if c[3]==0][1:4]
            for j,(case,(seed,cmd)) in enumerate(zip(source_cases,commands(slot,hand.limits,files))):
                s,p,*_ = case
                assert not s['received'] and not s['latch']
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                actions = [cmd*source.strength(i) for i in range(4)]
                _,_,q,steps = trial.evaluate(long,sim,arena,cut,[lambda k,*_,a=a:a[k] for a in actions])
                assert min(steps)>N
                rows.append(dict(index=j*4+slot,seed=seed,id=p['card']['id'],ref=s['ref'][:5].tolist(),
                                 u=cmd[:N].tolist(),q=q[:,:N+1].tolist()))
        assert len(rows)==3
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
                 pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def evidence(limits,ref,u,q):
    assert len(q)==len(u)+1
    return source.learn(limits,ref,np.array(q),np.vstack((u,np.zeros(5))))[:,PITCH]


def samples(files):
    out = []
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        out.extend(worker._read(path)['rows'])
    return sorted(out,key=lambda v:v['index'])


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
