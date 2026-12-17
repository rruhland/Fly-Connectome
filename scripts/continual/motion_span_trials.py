"""CL412. Evaluate the available movements on identical physical starts."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import motion_span as skill,random_credit_trials as prior
from .random_credit_trials import job,fit,digest,_read,_write

ROOT = Path('artifacts/cl412_motion_span')


def training(files):
    ids,keys,values = fit.load(files)
    keys,values = keys[::16],values[::16]
    rows = []
    for slot in range(4):
        p = fit.practice.ROOT/f'case-{slot}.json.gz'
        files.add(p)
        data = _read(p)
        assert all(digest(k)==v for k,v in data['pins'].items())
        rows.extend(data['rows'])
    np.testing.assert_array_equal(ids[::16,:2],[[r['id'],r['leg']] for r in rows])
    np.testing.assert_array_equal(values,[r['u'][5] for r in rows])
    won = np.array([bool(r['outcomes'][5]['side']) for r in rows])
    successful = keys[won],values[won]
    return set(ids[:,0]),(keys,values),successful,skill.basis(*successful)


def observe(t,long,a,sim,hand,s,commands,face):
    unique,ix = np.unique(commands,axis=0,return_inverse=True)
    ix = ix.ravel()
    native = sim.trajectories
    history = []
    def capture(*args,**kwargs):
        out = native(*args,**kwargs)
        if not history:
            history.append(kwargs['traces'][:,1:19,6:11].copy())
        return out
    with patch.object(sim,'trajectories',capture),job.native.source.surface(a,sim,job.LEVELS['regular']):
        out = job.native.branch(t,long,a,sim,hand,s,14,unique)
    encoders = history[0][ix]
    assert np.isfinite(encoders).all() and encoders.shape==(len(commands),18,5)
    results = job.measure(out,face)
    return dict(encoders=encoders.tolist(),outcomes=[results[i] for i in ix],
                branches=len(unique)+2*int(out['award'][:,0].sum()))


def run(slot,root=ROOT,policy=None):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {root/'PROTOCOL.md',Path(__file__),body.MODEL,job.motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (skill,prior,prior.held,prior.motor,fit,fit.practice,fit.cuts,fit.cuts.base,
        job,job.motor,job.motor.cam,job.motor.path,job.access,job.access.stand,job.native,job.native.source,
        job.native.old,job.native.advance,job.native.advance.a,t,t.A,long,body,face))
    seen,train,success,modes = training(files)
    samples = prior.inputs(int(policy is not None),files)
    if policy is not None:
        seen.update(policy.prepare(files))
    assert seen.isdisjoint({v[2] for v in samples})
    m = job.motor.Motor(False)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,j,uid,s,h,sign in samples[slot::4]:
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                q,u = prior.read(m.observer,train,h,sign)
                actions = skill.variations(modes,q,u,success) if policy is None else policy.read(modes,q,u)
                assert abs(actions).max()<=.8
                result = observe(t,long,a,sim,hand,s,actions,face)
                rows.append(dict(i=i,leg=j,id=uid,query=q.tolist(),commands=actions.tolist(),**result))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(root/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
