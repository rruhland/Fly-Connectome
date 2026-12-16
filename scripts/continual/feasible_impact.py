"""CL336. Offline constrained impact teacher. No simulator or outcome input."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from scipy.optimize import least_squares
from . import contact_warning as warning,game_contrast as branch,effect_servo as impact
from .contact_warning import policy,game,motor,optics,digest,_read,_write

ROOT = Path('artifacts/cl336_feasible_impact')


def fit(arm,shift,limits,f,aim,v,clock,q,ref,tick,goal):
    stride,lower,upper = limits[:,:5]
    limit = .8*stride
    # The sign of the normal is arbitrary for this two-sided blade.
    sign = np.sign(arm.pose(aim)[0,4])
    def residual(y,direction,record=False):
        pose,when = y[:5],y[5]
        ball,incoming = warning.at_clock(f,when)
        normal,speed = impact.effect(incoming,policy.flight.goal(ball,direction,'gravity'),1.90)
        hand = arm.pose(pose)[0]
        n = sign*hand[3:]
        offset = ball-hand[:3]-shift
        cross = offset-n*(offset@n)
        # Reserve two command intervals for the final velocity.
        h = when-tick
        gap = np.maximum(0.,np.abs(pose-ref-2*v)-limit*max(0.,h-4))
        reach = np.maximum(0.,np.abs(pose-q)-.045*h)
        loss = np.r_[(offset@n-.026)/.005,cross/.035,(normal-n)/.055,gap/.018,
                    reach/.035,(pose-aim)/1.4,(when-clock)/4.,.45*(direction!=goal)]
        if not record:
            return loss
        rate = impact.project(v,n,speed,arm.tangent(pose),offset,sign)
        return dict(cost=float(loss@loss),direction=direction,q=pose.tolist(),clock=float(when),
                adjusted=np.clip(rate,-limit,limit).tolist(),prior=v.tolist(),radial=float(np.linalg.norm(cross)),
                axial=float(offset@n-.026),cosine=float(n@normal),speed=float(speed),
                gap=float(np.linalg.norm(gap)),reach=float(np.linalg.norm(reach)))
    seed = np.r_[np.clip(aim,lower,upper),clock]
    variants = []
    for direction in (goal,-goal):
        result = least_squares(residual,seed,bounds=(np.r_[lower,clock-4],np.r_[upper,clock+4]),
                               args=(direction,),max_nfev=45)
        variants.append(residual(result.x,direction,True))
    return min(variants,key=lambda r:r['cost'])


def alternatives(arm,actor,shift,r,p):
    cue = r['tick']
    obs = p['obs'][cue:]
    _,x,q,ref = obs[0]
    g = warning.request(actor,arm,dict(x=x,q=q,ref=ref),r)
    found = []
    for i in (0,int(g[-1]-8)):
        report = warning.predict(actor,arm,shift,g,obs[:i+1])
        if report['forecasts']['online']['radius']>warning.RADIUS:
            found.append(i)
    if not found:
        return {}
    goals = {}
    for tick in sorted(set([0,min(found)])):
        _,_,q,ref = obs[tick]
        contact = fit(arm,shift,actor.limits,*g[1:],np.array(q),np.array(ref),tick,r['sign'])
        goals[tick] = contact
    return goals


def sequence(actor,ref,goal,tick,role):
    return policy.movement(actor,np.array(goal['q']),np.array(goal[role]),goal['clock']-tick,ref)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,motor.BANK,optics.gap.DATA,plan}
    files.update(Path(m.__file__) for m in (body,warning,branch,impact,game,policy,policy.servo,motor,motor.path,
                                        w,w.G.S.C.speed,w.N,far))
    ready = _read(plan)['ready']
    stand = game.cap.opening.live.base.stand
    actor,arm = motor.Motor(False),body.Arm()
    with np.load(optics.gap.DATA) as z:
        shift = z['shift']
    rows = []
    count = 0
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for group,leg,p,r in warning.histories(files):
            goals = alternatives(arm,actor,shift,r,p)
            if not goals:
                continue
            index = count
            count += 1
            if index%4!=slot:
                continue
            for tick,goal in goals.items():
                def commands(actor,arm,h,r,role):
                    return sequence(actor,h['ref'],goal,tick,role)
                with patch.object(branch,'request',commands):
                    cases = [branch.branch(a,w,actor,arm,ready,p,dict(r,tick=r['tick']+tick),leg,role)
                             for role in ('prior','adjusted')]
                rows.append(dict(index=index,launch=p['card']['id'],leg=leg,group=group,tick=tick,
                                 request=r,goal=goal,trials=cases))
                print(slot,index,tick,[c['side'] for c in cases],flush=True)
    assert count==7
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
