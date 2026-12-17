"""CL402. Compare identical targets across three public start instants."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import reach_window_prefix as prefix,reach_window as teacher,reach_window_capture as source,local_effects as job
from .reach_window_capture import ROOT,digest,_read,_write


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    native,access = job.native,job.access
    files = {ROOT/'PROTOCOL.md',Path(__file__),job.motor.BANK,body.MODEL,job.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (source,source.base,teacher,teacher.phase,teacher.phase.flight_goals,
        teacher.static,teacher.static.warning,teacher.phase.paths.fits,job,job.motor,job.motor.path,job.forecast,
        native,native.source,native.old,native.advance,native.advance.a,access,access.stand,t,t.A,long,body))
    inputs = list(source.cases(slot,files))
    arm,shift = body.Arm(),job.load_shift()
    limits = job.motor.Motor(False).limits
    cloud = teacher.static.cloud(arm,shift,limits)
    work,entries = [],[]
    for s,p,tick,j,meta,h in inputs:
        assert tick==meta['paid'] and j==meta['leg']
        targets = teacher.candidates(arm,shift,limits,cloud,meta,np.array(h['q']))
        issued = teacher.courses(targets,meta,p,limits[:,:5])
        assert abs(issued).max()<=.8
        moves,idx = np.unique(issued,axis=0,return_inverse=True)
        work.append((targets,moves,idx.ravel()))
        entries.append((s,p,tick,j,meta,moves,idx.ravel()[0]))
    pre = list(prefix.rollout(files,entries))
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for (_,p,tick,j,meta,_),(targets,moves,idx),(ix,states) in zip(inputs,work,pre,strict=True):
                k = meta['first']
                traces = np.zeros((len(moves),teacher.HORIZON,5))
                y = np.zeros((len(moves),3),bool)
                hit = np.zeros(len(moves),bool)
                for i,(s,blocked) in enumerate(states):
                    select = np.flatnonzero(ix==i)
                    access.relocate(a,s,hand,long,np.zeros(3))
                    history = []
                    original = sim.trajectories
                    def capture(*args,**kwargs):
                        v = original(*args,**kwargs)
                        if not history:
                            history.append(kwargs['traces'][:,:teacher.HORIZON-k,6:11].copy())
                        return v
                    with patch.object(sim,'trajectories',capture),native.source.surface(a,sim,job.LEVELS['regular']):
                        out = native.branch(t,long,a,sim,hand,s,teacher.HORIZON-k-32,moves[select,k:])
                    hit[select] = out['approach'][:,18]==1
                    y[select] = out['award']
                    traces[select,k:] = history[0]
                assert (hit[idx[0]],y[idx[0],0])==(meta['contact'],meta['legal'])
                np.testing.assert_allclose(traces[idx[0],k+1],p['obs'][tick+k+1][2],atol=1.e-9,rtol=0.)
                errors = []
                for i,target in enumerate(targets*len(teacher.ROLES),1):
                    at = round(target['clock'])-1
                    assert k<at<teacher.HORIZON
                    v = traces[idx[i],at]
                    errors.append(float(abs(v-target['q']).max()) if np.isfinite(v).all() else None)
                rows.append(dict(meta=meta,targets=targets,commands=moves.tolist(),index=idx.tolist(),
                      award=y[idx].tolist(),hit=hit[idx].tolist(),errors=errors,
                      same=[states[ix[r]][0]['same'] for r in idx],
                      blocked=[states[ix[r]][1] for r in idx],
                      branches=len(moves)+2*int(y[:,0].sum())))
                print(slot,meta['id'],meta['leg'],hit[idx[1:]].reshape(3,-1).sum(1),y[idx[1:],0].reshape(3,-1).sum(1),
                      y[idx[1:]].all(1).reshape(3,-1).sum(1),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
