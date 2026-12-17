"""CL421. Native action evaluation on the held histories."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import sys
import numpy as np
from . import curvature_policy as skill,pair_curvature_score as audit
from .pair_curvature_score import source,ROOT,digest,_read,_write
from .ball_request_trials import old,job,prior,fit,evaluator


def load(slot,files,m,arm):
    samples = old.inputs(slot,files)[1]
    ids = {v[2] for v in samples}
    practice = audit.rows(1-slot//2,files)
    assert ids.isdisjoint(r['id'] for r in practice)
    train = source.train(files,m,arm)
    assert ids.isdisjoint(r['id'] for r in train)
    return samples,skill.Policy(*audit.arrays(practice)),source.learn(train)['wins']


def test(m,h,sign,policy,bank):
    f = source.forecast(m,h['x'])
    u = source.skill.command(bank,'wins',f,sign,h['ref'],m.limits)
    x = np.r_[f,sign]
    actions,ns = [],[]
    for k in skill.ROLES:
        begin = perf_counter_ns()
        actions.append(skill.act(policy,k,x,u,h['ref'],m.limits))
        ns.append(perf_counter_ns()-begin)
    return np.stack(actions),ns


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',ROOT/'NATIVE.md',ROOT/'results.json',Path(__file__),body.MODEL,job.motor.BANK,
             job.forecast.optics.gap.DATA,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (skill,skill.fit,skill.interface,skill.interface.sensor,old,
        audit,source,source.skill,source.skill.motor,source.sensor,source.sensor.optical,source.sensor.optical.sensor,
        evaluator,prior,prior.held,fit,fit.cuts,fit.cuts.base,job,job.motor,job.motor.cam,
        job.motor.path,job.access,job.access.stand,job.native,job.native.source,job.native.old,
        job.native.advance,job.native.advance.a,job.half_table,t,t.A,long,body,face))
    assert _read(ROOT/'results.json')['advance']
    m = job.motor.Motor(False)
    samples,policy,bank = load(slot,files,m,body.Arm())
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,j,uid,s,h,sign in samples:
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                actions,ns = test(m,h,sign,policy,bank)
                assert abs(actions).max()<=.8
                result = evaluator.observe(t,long,a,sim,hand,s,actions,face)
                rows.append(dict(i=i,leg=j,id=uid,ns=ns,commands=actions.tolist(),**result))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
