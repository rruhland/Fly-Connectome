"""CL361. Conditional native probes from equal, externally recorded lessons."""
from pathlib import Path
from time import process_time
import os
import sys
import numpy as np
from . import credit_direction as study
from .credit_direction import ROOT,LEVELS,NAMES,source,memory,motor,_write,digest
from .archive_trials import access,native,half_table


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,memory.motor.BANK,motor.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(k.__file__) for k in (study,study.separation,study.separation.flight,study.live,
        study.surface,study.archive,source,source.live,memory,study.center,motor,motor.job,motor.actor,
        motor.actor.servo,motor.actor.control,motor.actor.flight,motor.forecast,memory.motor.path,memory.motor.cam,
        access,access.stand,native,native.source,native.old,native.advance,native.advance.a,half_table,t,t.A,long,body))
    arm,player = body.Arm(),memory.motor.Motor(False)
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for s,meta,u,seed in study.stream(slot,files,arm,player):
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                assert np.max(abs(u))<=.8
                unique,ix = np.unique(u,axis=0,return_inverse=True)
                ix = ix.ravel()
                with native.source.surface(a,sim,LEVELS[slot]):
                    out = native.branch(t,long,a,sim,hand,s,14,unique)
                y = out['award']
                hit = out['approach'][:,18]==1
                margin = 60*out['approach'][hit,0]-meta['tick']
                assert np.all(margin>0)
                side = half_table.outcome(y[:,0],out['landing'])
                rows.append(dict(**meta,unique=unique.tolist(),ix=ix.tolist(),sides=side[ix].tolist(),
                           hit=hit[ix].tolist(),stable=y[ix].all(1).tolist(),
                           margin=float(np.min(margin)) if len(margin) else None,
                           branches=len(unique)+2*int(y[:,0].sum())))
                print(slot,len(rows),len(unique),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,seed=seed,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
