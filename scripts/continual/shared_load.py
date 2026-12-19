"""CL625. Learn a common directional change per unit of commanded motion."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import os
import sys
import numpy as np
from . import edge_teacher as lab
from .edge_teacher import CHECKS,engine,cuts,digest,worker

ROOT = Path('artifacts/cl625_shared_load')
K = cuts.revise.K


def eligible(f):
    return abs(f[0])<.18 and f[4]>-3.20


def population():
    d = np.random.default_rng(625).normal(size=(32,5))
    d /= np.linalg.norm(d,axis=1,keepdims=True)
    d *= np.repeat([.015,.035],16)[:,None]
    d = np.vstack((d,np.eye(5)*.025))
    return np.vstack([np.zeros(5),d,-d])


def apply(u,vectors):
    a = u[None]+np.linalg.norm(u,axis=1)[None,:,None]*vectors[:,None,:]
    a[:,:K] = u[:K]
    return np.clip(a,-.8,.8)


def check_rates(batch,logged):
    # Native trials stop on a terminal event. Unexecuted rates are zero.
    expected = np.pad(batch,((0,0),(0,logged.shape[1]-batch.shape[1]),(0,0)))
    changed = np.any(expected!=logged,axis=2)
    ended = np.maximum.accumulate(changed,axis=1)
    assert not ended[:,:K].any() and not logged[ended].any()
    return (~ended).sum(1).tolist()


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(o.__file__) for o in (lab,engine,worker,cuts,cuts.recorder,cuts.revise,cuts.live,
        engine.access,engine.access.stand,engine.native,advance,advance.a,
        t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    train = worker.training(files)
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for s,p,tick,j,r,h in cuts.cases(slot,files):
                if not eligible(r['choice']['f']):
                    continue
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                u = cuts.command(train,p,tick,r)
                batch = apply(u,population())
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                awards,hits = [],[]
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    for dz in CHECKS:
                        out,pre = advance.extended(a,sim,cut if not dz else t.A.shifted(a,cut,dz),False,batch)
                        awards.append(out['legal'].astype(bool))
                        hits.append(out['approach'][:,18]==1)
                        if not dz:
                            prefix = check_rates(batch,out['rates'])
                            exit_v = [v[2:5].tolist() if v[1]==1 else None for v in out['exit']]
                rows.append(dict(id=p['card']['id'],leg=j,game=int(s['index'][0]),f=r['choice']['f'],
                    prefix=prefix,exit_v=exit_v,award=np.stack(awards,axis=1).tolist(),hit=np.stack(hits,axis=1).tolist()))
                print(slot,len(rows),rows[-1]['id'],sum(awards[0]),flush=True)
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
