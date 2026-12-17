"""CL419. Evaluate paired goals at identical starts with direct joint commands."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import sys
import numpy as np
from . import ball_request as skill,pulse_trials as old,public_lesson as sensor
from .pulse_trials import job,prior,fit,evaluator,digest,_read,_write

ROOT = Path('artifacts/cl419_ball_request')


def forecast(m,x):
    return m.observer.predict(*job.motor.cam.features(x))


def train(files,m,arm):
    rows = []
    shift = job.load_shift()
    for slot in range(4):
        for _,p,requests in fit.cuts.base.points(slot,files):
            for t,(j,r) in requests.items():
                f = forecast(m,p['obs'][t][1])
                v = sensor.measure(arm,shift,p['obs'][t:t+round(r['clock'])+12])
                u = np.zeros((46,5))
                used = np.array(p['actions'][t:t+46])[:,:5]
                u[:len(used)] = used
                rows.append(dict(id=p['card']['id'],leg=j,f=f.tolist(),u=u.tolist(),intended=r['sign'],
                    observed=None if v is None else skill.lateral(f,v),
                    won=bool(p['placements']['delivered'][j]['near_landed'])))
    assert len(rows)==70
    return rows


def learn(rows):
    return skill.memories(*(np.asarray([r[k] for r in rows],float if k=='observed' else None)
                          for k in ('f','u','intended','observed','won')))


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,job.motor.BANK,job.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (skill,skill.motor,skill.interface,skill.interface.sensor,old,sensor,
        sensor.optical,sensor.optical.sensor,evaluator,prior,prior.held,fit,fit.cuts,fit.cuts.base,job,
        job.motor,job.motor.cam,job.motor.path,job.access,job.access.stand,job.native,job.native.source,
        job.native.old,job.native.advance,job.native.advance.a,job.half_table,t,t.A,long,body,face))
    _,samples = old.inputs(slot,files)
    m = job.motor.Motor(False)
    training = train(files,m,body.Arm())
    assert {r['id'] for r in training}.isdisjoint(v[2] for v in samples)
    models = learn(training)
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for i,j,uid,s,h,sign in samples:
                job.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                f = forecast(m,h['x'])
                u,ns = [],[]
                for role in skill.ROLES:
                    for side in skill.SIDES:
                        begin = perf_counter_ns()
                        u.append(skill.command(models[role],role,f,side,h['ref'],m.limits))
                        ns.append(perf_counter_ns()-begin)
                actions = np.stack(u)
                assert abs(actions).max()<=.8
                result = evaluator.observe(t,long,a,sim,hand,s,actions,face)
                rows.append(dict(i=i,leg=j,id=uid,sign=sign,ref=list(h['ref']),f=f.tolist(),ns=ns,
                                 commands=actions.tolist(),**result))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,training=training,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
