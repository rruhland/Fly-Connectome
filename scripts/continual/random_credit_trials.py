"""CL410. One factual practice action per input. Score held shots with frozen readouts."""
from pathlib import Path
from time import process_time
import sys
import os
import numpy as np
from . import random_credit as skill,random_credit_cuts as held,motion_attention as motor
from . import motion_attention_fit as fit
from .motion_attention_fit import cuts,job,digest,_read,_write
from .random_credit_cuts import ROOT
from .random_credit import ROLES


def inputs(slot,files):
    source = held if slot else cuts
    ids = range(4) if slot else range(2)
    rows = []
    for k in ids:
        order = {p['card']['id']:i for i,p,_ in source.points(k,files)}
        for s,p,t,j,r,h in source.cases(k,files):
            uid = p['card']['id']
            rows.append((order[uid],j,uid,s,h,r['sign']))
    assert len(rows)==(81,55)[slot]
    return sorted(rows,key=lambda v:v[:2])


def read(observer,train,h,sign):
    f = observer.predict(*job.motor.cam.features(h['x']))
    query = np.r_[f,sign]
    return query,motor.recall(*train,query,'small')


def test(models,x,u):
    return np.stack([skill.perturb(u,models[k].read(x),np.zeros(10))[0] for k in ROLES])


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,job.motor.BANK,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (held,skill,motor,fit,cuts,cuts.base,job,job.motor,job.motor.cam,
              job.motor.path,job.access,job.access.stand,job.native,job.native.source,job.native.old,
              job.native.advance,job.native.advance.a,t,t.A,long,body,face))
    ids,keys,values = fit.load(files)
    train = keys[::16],values[::16]
    samples = inputs(slot,files)
    seen = set(ids[:,0])
    if slot:
        path = ROOT/'case-0.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        seen.update(r['id'] for r in d['rows'])
        models = skill.train(d['rows'])
    else:
        policy = skill.Policy()
        rng = np.random.default_rng(410)
    assert seen.isdisjoint({v[2] for v in samples})
    m = job.motor.Motor(False)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,j,uid,s,h,sign in samples:
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                q,u = read(m.observer,train,h,sign)
                x = skill.key(q)
                entry = dict(i=i,leg=j,id=uid,query=q.tolist())
                if slot:
                    actions = test(models,x,u)
                else:
                    z = skill.draw(rng)
                    skill.draw(rng)  # independent assignment for the broken-credit audit
                    prior = policy.read(x)
                    action,fraction = skill.perturb(u,prior,z)
                    actions = action[None]
                    entry.update(draw=z.tolist(),before=prior.tolist(),fraction=fraction.tolist())
                assert abs(actions).max()<=.8
                unique,ix = np.unique(actions,axis=0,return_inverse=True)
                with job.native.source.surface(a,sim,job.LEVELS['regular']):
                    out = job.native.branch(t,long,a,sim,hand,s,14,unique)
                result = job.measure(out,face)
                results = [result[v] for v in ix.ravel()]
                if not slot:
                    entry['legal'] = bool(results[0]['side'])
                    policy.write(x,z,fraction,entry['legal'])
                rows.append(dict(entry,commands=actions.tolist(),outcomes=results,
                         branches=len(unique)+2*int(out['award'][:,0].sum())))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
