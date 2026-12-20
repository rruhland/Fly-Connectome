"""CL679. Two native actuator responses to the same public commands."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import action_sense as source
from .action_sense import fork,engine,worker,digest

ROOT = Path('artifacts/cl679_paired_dynamics')
FACTOR = .60


def weaken(sim,factor):
    # This is the physics engine's isolated copy for measuring returns.
    m = sim.model
    axes = np.asarray(sim.axes)[:5]
    gain = m.actuator_gainprm[axes,0].copy()
    bias = m.actuator_biasprm[axes,1:3].copy()
    assert len(axes)==5 and min(gain)>0 and max(bias[:,1])<0
    np.testing.assert_array_equal(gain,-bias[:,0])
    m.actuator_gainprm[axes,0] *= factor
    m.actuator_biasprm[axes,1] *= factor
    np.testing.assert_array_equal(m.actuator_gainprm[axes,0],factor*gain)
    np.testing.assert_array_equal(m.actuator_biasprm[axes,1],-factor*gain)
    np.testing.assert_array_equal(m.actuator_biasprm[axes,2],bias[:,1])
    return dict(gain=gain.tolist(),damping=(-bias[:,1]).tolist(),factor=factor,axes=axes.tolist())


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long,tt2310_rapid_practice as t
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    src = source.ROOT/f'case-{slot}.json.gz'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,Path(source.__file__)}
    d = worker._read(src)
    assert all(digest(k)==v for k,v in d['pins'].items())
    rows = []
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
            setup = weaken(sim,FACTOR)
            for item,old in zip(source.records(slot,files),d['rows'],strict=True):
                (s,p,tick,j,r,h),key,tapes,original,n = item
                assert (old['id'],old['leg'],old['key'])==(p['card']['id'],j,key.tolist())
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                def actor(v):
                    return lambda i,q,ref:v[i]
                out,u,q,steps = fork.evaluate(long,sim,arena,cut,[actor(v) for v in tapes])
                for i,length in enumerate(steps):
                    np.testing.assert_array_equal(u[i,:length],tapes[i,:length])
                    np.testing.assert_array_equal(q[i,0],h['q'])
                side = engine.half_table.outcome(out['legal'],out['landing'])
                rows.append(dict(id=old['id'],leg=j,steps=steps,q=q.tolist(),u=u.tolist(),side=side.tolist()))
                print(slot,len(rows),sum(steps),flush=True)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,setup=setup,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
