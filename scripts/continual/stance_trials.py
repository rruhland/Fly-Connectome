"""CL1111. Test an assisted pre-strike state with the native guard active."""
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import free_stance as study
from .free_stance import ROOT,model,prior,fit
from .reverse_trials import body,states,engine,memory,load,worker,digest


def prepare(a,hand,long,guard,s,goal):
    import mujoco
    from scripts.experimental import tt29_rally_physics as phy
    body.restore(s,a,hand,long)
    q,v,c = body.axes(a)
    inc = a._joint_increments[c]
    torque = a.model.actuator_forcerange[c].copy()
    d = a.data
    d.qpos[a._ball_joint] += 10.
    initial = d.ctrl[c][:5].copy()
    # Smoothstep peak rate is 1.5 times the average rate.
    duration = max(50,int(np.ceil(np.max(1.5*abs(goal-initial)/(.8*8*inc[:5])))))
    for i in range(duration+46):
        prev = a.joints.copy()
        for k in range(8):
            w = min((8*i+k+1)/(8*duration),1.)
            target = initial+(goal-initial)*(3.-2.*w)*w**2
            assert np.all(abs(target-d.ctrl[c[:5]])<=.8*inc[:5]+1.e-10)
            d.ctrl[c[:5]] = target
            rate = d.qvel[a._near_dofs]/phy.NOMINAL_NO_LOAD
            a.model.actuator_forcerange[c] = torque*np.clip(1+rate[:,None]*[1.,-1.],0.,1.)
            try:
                mujoco.mj_step(a.model,d)
            finally:
                a.model.actuator_forcerange[c] = torque
        if guard.violations(d,update=False):
            return None,'preparation'
    donor = dict(qpos=d.qpos[q].copy(),qvel=d.qvel[v].copy(),warm=d.qacc_warmstart[v].copy(),
                 ref=d.ctrl[c].copy(),prev=prev)
    state = body.swap(a,hand,long,s,donor)
    if state is None:
        return None,'overlap'
    engine.access.relocate(a,state,hand,long,np.zeros(3))
    if guard.violations(a.data,update=False):
        return None,'initial'
    return state,None


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as optical,tt29_rally_physics as phy
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP,optical.MODEL,engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (study,model,prior,model.teach,fit,model.teach.geometry,
        model.teach.geometry.warning,body,states,states.capture,memory,worker,engine,engine.access,
        engine.access.stand,engine.native,advance,advance.a,t,t.A,long,long.C,long.C.B,long.C.L.F,
        long.P.cache,long.P.E,optical,phy))
    old = load(prior.ROOT/f'case-{slot}.json.gz',files)
    index = {(r['id'],r['leg']):r for r in old['rows']}
    expected = {(r['id'],r['leg']):r for r in load(model.ROOT/'results.json',files)['rows']}
    base = load(states.ROOT/f'case-{slot}.json.gz',files)['rows']
    cap = np.array(old['cap'])
    arm,shift = optical.Arm(),engine.load_shift()
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        limits = hand.limits[:,:5]
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for b,(s,p,tick,j,r,h) in zip(base,states.cases(slot,files),strict=True):
                uid = p['card']['id']
                assert (uid,j)==(b['id'],b['leg'])
                if (uid,j) not in index:
                    continue
                prev = index.pop((uid,j))
                report = expected[uid,j]
                f = np.array(r['choice']['f'])
                ref = np.array(h['ref'])[:5]
                assert f.tolist()==prev['f'] and ref.tolist()==prev['original']['ref']
                code = study.recover(arm,shift,ref,cap,f,limits,report['free'])
                goals = study.starts(ref,code,cap)
                np.testing.assert_allclose(abs(goals['deficit']-ref),report['free']['deficit'],atol=1.e-10)
                scores = {}
                for k,goal in goals.items():
                    if np.max(abs(goal-ref))<1.e-10:
                        state,reason = s,None
                    else:
                        state,reason = prepare(a,hand,long,guard,s,goal)
                    if reason:
                        scores[k] = dict(reason=reason,hit=False,wins=[False]*3)
                        continue
                    tape = [study.movement(code,goal,limits)]
                    if k=='usual':
                        tape.append(memory.decode(np.array(b['code']),60*f[2],ref,limits))
                    with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                        trial = prior.evaluate(t,long,a,sim,hand,state,np.stack(tape))
                    for l,name in enumerate([k,'original'][:len(tape)]):
                        scores[name] = dict(reason=None,hit=trial['hits'][0][l],
                            wins=[w[l] for w in trial['wins']],stamp=prior.study.prior.stamp(tape[l]),
                            initial=state['q'][:5].tolist())
                assert scores['original']['wins']==[w[0] for w in b['wins']]
                rows.append(dict(id=uid,game=b['game'],leg=j,f=f.tolist(),ref=ref.tolist(),code=code.tolist(),
                                 feasible=bool(report['free']['feasible']),scores=scores))
                print(slot,len(rows),[k for k,v in scores.items() if v['wins'][0]],flush=True)
    finally:
        a.close()
        stock.close()
    assert not index
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
