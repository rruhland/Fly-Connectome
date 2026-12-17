"""CL430. Paired historical visual inputs and physically executed early motions."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import sys
import numpy as np
from . import anticipatory_cuts as cuts,anticipatory_path as skill,image_delay_trials as prior
from .anticipatory_cuts import ROOT,digest,_read,_write
from .image_delay_trials import job,fit


def panel(m,n,files):
    rows = []
    for slot in range(2*n,2*n+2):
        for s,p,t,j,r,h in cuts.cases(slot,files):
            i = int(s['index'][0])
            seq = [v[1] for v in p['obs'][t:r['tick']+1]]
            assert 1<=len(seq)<=14 and seq[-1][1]<=.15 and seq[-1][4]<-.85
            final = skill.query(m.observer,seq[-1])
            obs = skill.observe(m.observer,seq)
            rows.append((i,j,p['card']['id'],s,h,r['sign'],obs,final))
    assert len(rows)==(81,55)[n]
    return sorted(rows,key=lambda r:r[:2])


def stream(m,n,files):
    a,b = panel(m,n,files),panel(m,1-n,files)
    ids,k,v = fit.load(files)
    assert set(r[2] for r in a).isdisjoint({r[2] for r in b}|set(ids[:,0]))
    train = k[::16],v[::16]
    online,frozen = skill.Predictor(),skill.Predictor()
    for *_,obs,final in b:
        frozen.learn(skill.examples(obs,final))
    for i,j,uid,s,h,sign,obs,final in a:
        if not j:
            reset = skill.Predictor()
        memory = [online,reset,frozen]
        pred = list(skill.readout(obs,final,memory))
        log = dict(i=i,leg=j,id=uid,lead=len(obs),memory=[z.n for z in memory],sign=sign,
                   pred=[[None if x is None else x.tolist() for x in row] for row in pred],final=final.tolist())
        yield log,s,h,train
        for z in memory[:2]:
            z.learn(skill.examples(obs,final))


def actions(m,r,h,train):
    return np.stack([skill.commands(train,np.array(r['final']),r['sign'],h['ref'],m.limits,
                     [None if v[k] is None else np.array(v[k]) for v in r['pred']],age,role=='wait')
                     for age in skill.AGES for k,role in enumerate(skill.ROLES)])


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,job.motor.BANK,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (skill,skill.timing,skill.timing.interface,skill.timing.interface.sensor,
        skill.motor,skill.cam,cuts,cuts.base,fit,job,job.motor,job.motor.cam,job.motor.path,job.access,
        job.access.stand,job.native,job.native.source,job.native.old,job.native.advance,job.native.advance.a,
        job.half_table,t,t.A,long,body,face))
    m = job.motor.Motor(False)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for r,s,h,train in stream(m,slot//2,files):
                if r['i']%2!=slot%2:
                    continue
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                begin = perf_counter_ns()
                u = actions(m,r,h,train)
                ns = perf_counter_ns()-begin
                assert abs(u).max()<=.8
                unique,ix = np.unique(u,axis=0,return_inverse=True)
                with job.native.source.surface(a,sim,job.LEVELS['regular']):
                    out = job.native.branch(t,long,a,sim,hand,s,skill.HORIZON-32,unique)
                results = job.measure(out,face)
                rows.append(dict(r,ns=ns,commands=u.tolist(),outcomes=[results[i] for i in ix.ravel()],
                                 branches=len(unique)+2*int(out['award'][:,0].sum())))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
