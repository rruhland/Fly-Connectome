"""CL1002. Spend previous timing evidence from the first tick of the next stroke."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import phase_controls as prior
from .phase_controls import job, practice, drive, engine, states, worker, load, digest

ROOT = Path('artifacts/cl1002_early_phase')


def advance(tape,shift,clock):
    if not shift:
        return tape.copy()
    end = int(np.clip(np.floor(clock)-shift-4,10,len(tape)-shift))
    # Only the first four commands are known at the initial optical cue.
    # Continue the fourth rate until the revision arrives. Distribute
    # the resulting displacement discrepancy over the remaining approach.
    scale = (end+shift)/end
    pos = np.vstack([np.zeros(5),np.cumsum(tape,axis=0)])
    t = np.arange(len(pos))
    path = np.stack([np.interp(t+np.minimum(t/end,1.)*shift,t,x) for x in pos.T],axis=1)
    prefix = np.stack([np.interp(t[:5]*scale,t[:5],x) for x in pos[:5].T],axis=1)
    prefix += np.maximum(t[:5]*scale-4,0)[:,None]*tape[3]
    path[4:end] += ((end-t[4:end])/(end-4))[:,None]*(prefix[4]-path[4])
    path[:4] = prefix[:4]
    u = np.diff(path,axis=0)
    u[3] = prefix[4]-prefix[3]  # exact independence of the revision
    return np.clip(u,-.8,.8)


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(m.__file__) for m in (prior,job,practice,drive,drive.native,drive.advance,
        drive.advance.a,states,states.capture,engine,worker,engine.access,engine.access.stand,
        engine.native,t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    old = {(r['id'],r['leg']):r for r in load(practice.ROOT/f'case-{slot}.json.gz',files)['rows']}
    known = {(r['id'],r['leg'],r['body']):r for r in load(prior.ROOT/f'case-{slot}.json.gz',files)['rows']}
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    records = []
    execute = drive.native.execute
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for s,p,tick,j,r,h in states.cases(slot,files):
                key = p['card']['id'],j
                if key not in old:
                    continue
                b = old.pop(key)
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                tape,clock = np.array(b['tape']),r['clock']
                assert states.source.revise.K==4
                batch = np.stack([advance(tape,i,clock) for i in range(4)]+
                                 [job.adjust(tape,i,clock) for i in range(1,4)])
                assert abs(batch).max()<=.8
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    for i,(factor,lag) in enumerate(practice.BODIES):
                        saved = []
                        def capture(*args,**kwargs):
                            q,res = execute(*args,**kwargs)
                            saved.append(q)
                            return q,res
                        with patch.object(drive.native,'execute',capture):
                            prefix,approach,y = drive.evaluate(t,long,a,sim,hand,s,14,
                                                               drive.deliver(batch,lag),factor)
                        addressed = [0,4,5,6]
                        np.testing.assert_array_equal(prefix[addressed,:7],np.tile(b['q'][i],(4,1,1)))
                        ref = known.pop((*key,i))
                        np.testing.assert_array_equal(y[addressed],ref['wins'])
                        q, = saved
                        q[:,0] = s['q'][:5]
                        near = approach[approach[:,18]==1,0]*60.
                        good = np.isfinite(q).all(axis=(0,2))
                        n = min(ref['n'],int(np.floor(min([clock,46.,*near]))),int(good.cumprod().sum())-1)
                        assert n>6
                        records.append(dict(game=b['game'],leg=j,id=key[0],body=i,n=n,clock=clock,
                            q=prefix[:4,:7].tolist(),wins=y.tolist(),**job.measure(q,batch,n)))
                if j==p['offers']-1:
                    print(slot,key,len(records),flush=True)
            assert not old and not known
    finally:
        a.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=records,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
