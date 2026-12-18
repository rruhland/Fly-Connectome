"""CL439. Earlier interception tests on disjoint histories."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import sys
import numpy as np
from . import intercept as skill,motion_tempo_trials as archive,pulse_trials as old
from .pulse_trials import job,prior,fit,evaluator,digest,_read,_write

ROOT = Path('artifacts/cl439_intercept')


def load(slot,files):
    _,samples = old.inputs(slot,files)
    ids,keys,values = fit.load(files)
    assert set(ids[:,0]).isdisjoint(v[2] for v in samples)
    return samples,(keys[::16],values[::16])


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,job.motor.BANK,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (skill,skill.interface,skill.interface.sensor,old,
        evaluator,prior,prior.held,prior.motor,fit,fit.cuts,fit.cuts.base,job,job.motor,job.motor.cam,
        job.motor.path,job.access,job.access.stand,job.native,job.native.source,job.native.old,
        job.native.advance,job.native.advance.a,job.half_table,t,t.A,long,body,face))
    samples,train = load(slot,files)
    path = archive.ROOT/f'case-{slot}.json.gz'
    files.update([path,Path(archive.__file__)])
    originals = _read(path)['rows']
    assert len(samples)==len(originals)
    m = job.motor.Motor(False)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,j,uid,s,h,sign in samples:
                q,u = prior.read(m.observer,train,h,sign)
                before = originals[len(rows)]
                assert (i,j,uid)==(before['i'],before['leg'],before['id'])
                np.testing.assert_array_equal(q,before['q'])
                begin = perf_counter_ns()
                actions = skill.read(train,q,h['ref'],m.limits)
                ns = perf_counter_ns()-begin
                assert abs(actions).max()<=.8
                np.testing.assert_array_equal(actions[0],before['commands'][0])
                if skill.low(q):
                    job.access.relocate(a,s,hand,long,np.zeros(3))
                    assert not guard.violations(a.data,update=False)
                    result = evaluator.observe(t,long,a,sim,hand,s,actions,face)
                    assert result['outcomes'][0]==before['outcomes'][0]
                else:
                    assert np.all(actions==actions[0])
                    result = dict(outcomes=[before['outcomes'][0]]*len(actions),
                                  encoders=[before['encoders'][0]]*len(actions),branches=0)
                rows.append(dict(i=i,leg=j,id=uid,q=q.tolist(),ns=ns,commands=actions.tolist(),**result))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
