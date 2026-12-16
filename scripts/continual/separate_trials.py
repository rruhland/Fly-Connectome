"""CL339. Match prior CL310 native branches with the new optical credit rule."""
from pathlib import Path
import sys
import os
import numpy as np
from time import process_time,perf_counter_ns
from . import continual_arrival as actor, drive_surface_trials as base
from .drive_surface_trials import motor,native,access,LEVELS,digest,_read,_write
from .tool_contrast import half_table

from . import separate_surprises as learner
from .separate_surprises import ROOT


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as kine
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,kine.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(mod.__file__) for mod in (learner,learner.flight,base,actor,actor.table,actor.control,actor.servo,
        actor.flight,actor.table.prior,motor,motor.cam,motor.path,base.source,base.source.job,
        base.source.repeat,native,native.source,native.old,native.advance,native.advance.a,
        half_table,access,t,t.A,long,kine))
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    inputs = list(base.source.inputs(files))
    arm,player = kine.Arm(),motor.Motor(False)
    mode = ('regular','muted')[slot//2]
    sign = (-1,1)[slot%2]
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for panel in range(3):
                streams = [learner.Memory(k) for k in learner.ROLES]
                for group,s,r,_,tracks in inputs:
                    if group!=panel:
                        continue
                    h = r['h']
                    access.relocate(a,s,body,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    u,f,d = actor.decisions(player,arm,h,streams,sign)
                    assert abs(u).max()<=.8
                    unique,inv = np.unique(u,axis=0,return_inverse=True)
                    inv = inv.ravel()
                    with native.source.surface(a,sim,LEVELS[mode]):
                        out = native.branch(t,long,a,sim,body,s,14,unique)
                    y = out['award']
                    side = half_table.outcome(y[:,0],out['landing'])[inv]
                    hit = out['approach'][:,18]==1
                    tick,label = motor.cam.measurement(tracks[mode])
                    margins = 60*out['approach'][hit,0]-tick
                    assert all(margins>0),(panel,r['launch'],margins)
                    begin = perf_counter_ns()
                    streams[1].update(f,d,label,tracks[mode][:tick+1])
                    elapsed = perf_counter_ns()-begin
                    for model in (streams[0],streams[2],streams[3]):
                        model.update(f,d,label,tracks[mode][:tick+1])
                    rows.append(dict(panel=panel,launch=r['launch'],h=h,tick=tick,label=label.tolist(),
                        u=unique.tolist(),index=inv.tolist(),sides=side.tolist(),hit=hit[inv].tolist(),
                        margin=float(margins.min()) if len(margins) else None,stable=y[inv].all(1).tolist(),
                        ns=elapsed,branches=len(unique)+2*int(y[:,0].sum())))
                print(slot,panel,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,mode=mode,sign=sign,cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
