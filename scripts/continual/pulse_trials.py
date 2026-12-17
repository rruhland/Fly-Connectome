"""CL416. Short acquisition and matched native tests at finite precision."""
from pathlib import Path
from time import process_time,perf_counter_ns
import os
import sys
import numpy as np
from . import achieved_games as table,motion_span_trials as evaluator,pulse_feedback as skill
from .motion_span_trials import job,prior,fit,digest,_read,_write

ROOT = Path('artifacts/cl416_pulse_feedback')


def inputs(slot,files):
    panel,half = divmod(slot,2)
    s,p,t,j,r,h = next(fit.cuts.base.cases(slot,files))
    uid = p['card']['id']
    assert not j
    practice = uid,s,h,r['sign']
    n = (12,8)[panel]
    test = [z for z in prior.inputs(panel,files) if z[0]//n==half]
    assert uid not in [z[2] for z in test]
    return practice,test


def goals(player,h,sign):
    obj = dict(h,q=skill.sensor.encoder(np.array(h['q'])),ref=np.array(h['ref']))
    player.cue(obj,sign)
    return player.goal,player.speed,player.clock


def explore(player,uid,h,sign):
    goal,_,t = goals(player,h,sign)
    ref,limits = np.array(h['ref']),player.bank.limits
    acts = skill.activities(uid,ref,limits,goal,t)
    return np.stack([skill.quantize(ref,limits,u) for u in acts])


def train(limits,h,u,record):
    q0 = np.array(h['q'])[:5]
    q = np.concatenate([np.tile(q0,(3,1,1)),np.array(record['encoders'])],axis=1)
    return skill.train(skill.sensor.encoder(q),u,limits[0,:5])


def commands(policy,player,h,sign):
    request = goals(player,h,sign)
    return np.stack([skill.motion(policy[k],np.array(h['ref'])[:5],player.bank.limits,*request) for k in skill.ROLES])


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {ROOT/'PROTOCOL.md',Path(__file__),body.MODEL,job.motor.BANK,job.forecast.optics.gap.DATA,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(m.__file__) for m in (skill,skill.sensor,table,table.fast,table.fast.live,table.fast.policy,
        table.fast.ensemble,table.fast.ensemble.center,table.fast.ensemble.forecast,evaluator,prior,prior.held,
        fit,fit.cuts,fit.cuts.base,job,job.motor,job.motor.cam,job.motor.path,job.access,job.access.stand,
        job.native,job.native.source,job.native.old,job.native.advance,job.native.advance.a,t,t.A,long,body,face))
    (uid,s,h,sign),samples = inputs(slot,files)
    player = table.Player(body.Arm(),'cold',table.skill.Policy(job.motor.Motor(False).limits[0]))
    a,hand,sim,stock,guard = job.access.setup(t,core,np.zeros(3))
    delay = 2*(slot//2)
    def execute(state,u):
        assert np.abs(u).max()<=.8
        job.access.relocate(a,state,hand,long,np.zeros(3))
        assert not guard.violations(a.data,update=False)
        delivered = np.pad(u,((0,0),(delay,0),(0,0)))[:,:46].copy()
        return evaluator.observe(t,long,a,sim,hand,state,delivered,face)
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            u = explore(player,uid,h,sign)
            record = execute(s,np.pad(u,((0,0),(0,28),(0,0))))
            assert min(v.get('tick',100) for v in record['outcomes'])>18
            before = perf_counter_ns()
            filters = train(player.bank.limits,h,u,record)
            policy = skill.weights(filters)
            cost = perf_counter_ns()-before
            example = dict(id=uid,commands=u.tolist(),filters={k:np.asarray(v).tolist() for k,v in filters.items()},
                           fit_ns=cost,**record)
            for i,j,uid,s,h,sign in samples:
                begin = perf_counter_ns()
                actions = commands(policy,player,h,sign)
                ns = perf_counter_ns()-begin
                row = execute(s,actions)
                rows.append(dict(i=i,leg=j,id=uid,commands=actions.tolist(),ns=ns,**row))
                print(slot,len(rows),flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,practice=example,delay=delay,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
