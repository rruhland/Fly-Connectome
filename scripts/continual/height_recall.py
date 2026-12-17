"""CL403. Evaluate height calibration with identical physical arm-relative starts."""
from pathlib import Path
from unittest.mock import patch
from time import process_time
import sys
import os
import numpy as np
from . import active_revision_trials as previous
from .active_revision_trials import cuts,agent,job,digest,_read,_write

ROOT = Path('artifacts/cl403_height_recall')
ROLES = ('raw','full','half','reverse')
DROP = .05
MOVE = np.array([0.,0.,-DROP])


def issue(player,arm,shift,h,r):
    f = previous.forecast(player,h,r)
    def commands(delta):
        relative = f.copy()
        relative[1] += delta
        return agent.movement(player,arm,shift,relative,np.array(r['estimate']),h['q'],h['ref'],r['sign'])
    return np.stack([commands(k) for k in (0.,DROP,DROP/2,-DROP)])


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    access,native = job.access,job.native
    reference = previous.ROOT/f'case-{slot}.json.gz'
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,job.motor.BANK,reference,
             job.forecast.optics.gap.DATA,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (cuts,cuts.base,job,job.motor,job.motor.path,job.forecast,
          previous,agent,agent.fast,agent.fast.ensemble,agent.fast.ensemble.center,agent.policy,
          agent.policy.table,native,native.source,native.old,native.advance,native.advance.a,
          access,access.stand,t,t.A,long,body,face))
    prior = _read(reference)
    assert all(digest(k)==v for k,v in prior['pins'].items())
    inputs = list(cuts.cases(slot,files))
    player,arm,shift = job.motor.Motor(False),body.Arm(),job.load_shift()
    rows = []
    shared = t.L.setup(core)
    for move in (np.zeros(3),MOVE):
        with patch.object(t.L,"setup",lambda _:shared):
            a,hand,sim,stock,guard = access.setup(t,core,move)
        origin = a.model.body('learner_base').pos.copy()
        if not move.any():
            baseline = origin
        np.testing.assert_allclose(origin,baseline+move,atol=1.e-12,rtol=0.)
        np.testing.assert_array_equal(origin,sim.model.body('learner_base').pos)
        try:
            with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
                if move.any():
                    gap = access.shoulder(a)
                for n,((s,p,tick,j,r,h),ref) in enumerate(zip(inputs,prior['rows'],strict=True)):
                    key = p['card']['id']
                    assert (key,j)==(ref['id'],ref['leg'])
                    new = access.relocate(a,s,hand,long,move)
                    assert not guard.violations(a.data,update=False)
                    if not move.any():
                        rows.append(dict(id=key,leg=j,ball=a.ball.tolist(),blade=a.data.geom('learner_racket').xpos.tolist()))
                        issued = np.array(ref['u'][:1])
                    else:
                        np.testing.assert_array_equal(a.ball,rows[n]['ball'])
                        np.testing.assert_allclose(a.data.geom('learner_racket').xpos,np.array(rows[n]['blade'])+move,
                                                   atol=1.e-10,rtol=0.)
                        issued = issue(player,arm,shift,h,r)
                        np.testing.assert_array_equal(issued[0],ref['u'][0])
                    assert abs(issued).max()<=.8
                    u,idx = np.unique(issued,axis=0,return_inverse=True)
                    with native.source.surface(a,sim,job.LEVELS['regular']):
                        out = native.branch(t,long,a,sim,hand,new,14,u)
                    scores = job.measure(out,face)
                    results = [scores[i] for i in idx.ravel()]
                    branches = len(u)+2*int(out['award'][:,0].sum())
                    if not move.any():
                        assert results[0]==ref['outcomes'][0]
                        rows[n].update(original=results[0],branches=branches)
                    else:
                        rows[n].update(issued=issued.tolist(),outcomes=results,branches=rows[n]['branches']+branches)
                        print(slot,n,flush=True)
        finally:
            a.close()
    stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,gap=float(gap),
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
