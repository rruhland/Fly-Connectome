"""CL637. Compare direct feedback with the rolling player in native physics."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import os
import sys
import numpy as np
from . import motor_bridge as bridge, braking_credit as base
from .braking_credit import cuts,worker,digest,engine,fork,decisions

ROOT = Path('artifacts/cl637_motor_bridge')
ROLES = ('rolling','full','blind','average','historical','broken')


def actors(model,key,tape):
    return [lambda t,q,ref:tape[t],*model.actors(key)]


def exercise(t,env,cut,key,tape,model,info,p):
    out,u,q,steps = fork.evaluate(*env,cut,actors(model,key,tape))
    side = engine.half_table.outcome(out['legal'],out['landing'])
    hit = out['approach'][:,18]==1
    engine.check(p,info['leg'],dict(side=int(side[0]),hit=bool(hit[0])))
    awards = np.zeros((len(ROLES),3),bool)
    awards[:,0] = out['legal']
    idx = np.flatnonzero(awards[:,0])
    if len(idx):
        for k,dz in enumerate((-.001,.001),1):
            changed = t.A.shifted(env[2],cut,dz)
            others = actors(model,key,tape)
            proof,*_ = fork.evaluate(*env,changed,[others[i] for i in idx])
            awards[idx,k] = proof['legal']
    return dict(**info,awards=awards.tolist(),steps=steps,side=side.tolist(),hit=hit.tolist(),
                u=u.tolist(),q=q.tolist())
def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (base,bridge,cuts,cuts.recorder,worker,cuts.revise,cuts.live,
        fork,engine,engine.access,engine.access.stand,engine.motor,engine.motor.cam,engine.motor.path,
        engine.native,engine.native.advance,engine.native.advance.a,engine.half_table,
        body,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    train = worker.training(files)
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    model = bridge.Bank(files,hand.limits[:,:5])
    rows = []
    # Match the replay command horizon, including the closest-approach window on misses.
    replay = engine.native.advance.a
    with patch.object(replay,"LENGTH",fork.H):
        proof = replay.instrumented.__wrapped__(False)
    try:
        with patch.multiple(replay,LENGTH=fork.H,instrumented=lambda latch:proof), \
                t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            for cut,key,tape,info,p in decisions(slot,files,hand,long,train,True):
                r = exercise(t,(long,sim,arena),cut,key,tape,model,info,p)
                rows.append(r)
                print(slot,len(rows),r['side'][0],sum(all(a) for a in r['awards']),flush=True)
    finally:
        arena.close()
        stock.close()
    name = 'case'
    worker._write(ROOT/f'{name}-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
