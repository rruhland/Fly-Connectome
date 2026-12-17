"""CL411. Reobserve actual randomized attempts with a public camera."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import random_credit_trials as trial,public_lesson as public
from .random_credit_trials import cuts,job,_read,_write,digest

ROOT = Path('artifacts/cl411_observed_effect')


def replay(a,res,env,roi,p,cut,r,ready):
    camera,rig,stride,lo,hi = res
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    ref = np.array(ready)
    for action in p['actions'][:cut]:
        _,_,end,cap,_ = a.exchange(np.array(action),env.S.MP.FAR_COMMAND)
        assert not end and not cap
        ref = np.clip(ref+stride*np.array(action),lo,hi)
    np.testing.assert_array_equal(a.joints[:5],p['obs'][cut][2])
    np.testing.assert_array_equal(ref[:5],p['obs'][cut][3])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    actions = np.array(r['commands'][0])
    obs = []
    won = False
    for i in range(140):
        if i<50:
            q = a.joints.copy()
            _,x,*_ = sensor.step(i,camera,q)
            obs.append([False,None if x is None else x.tolist(),q[:5].tolist(),ref[:5].tolist()])
        u = np.r_[actions[i],0.] if i<len(actions) else np.zeros(6)
        ref = np.clip(ref+stride*u,lo,hi)
        n = len(a.events)
        _,_,end,cap,_ = a.exchange(u,env.S.MP.FAR_COMMAND)
        assert not cap
        won = any(e['kind']=='legal_return' and e['side']==1 for e in a.events[n:])
        if won or end:
            break
    else:
        raise RuntimeError('unresolved arm outcome')
    return obs,won,i+1


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    begin = process_time()
    plan = env.S.C.NEAR.source.PLAN
    ready = _read(plan)['ready']
    stand = cuts.base.game.cap.opening.live.base.stand
    path = trial.ROOT/'case-0.json.gz'
    files = {path,plan,ROOT/'PROTOCOL.md',body.MODEL,job.forecast.optics.gap.DATA,Path(__file__)}
    files.update(Path(m.__file__) for m in (trial,public,public.optical,public.optical.sensor,job,cuts,
          stand,w,w.W,w.N,far,env,roi,roi.ROI,env.S.C,env.S.V,body,cuts.base.game.cap.opening))
    practice = _read(path)
    assert all(digest(k)==v for k,v in practice['pins'].items())
    cases = {(p['card']['id'],leg):(p,t) for i,p,g in cuts.points(slot%2,files) for t,(leg,r) in g.items()}
    arm,shift = body.Arm(),job.load_shift()
    rows = []
    with stand.arena_context():
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        cuts.base.game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for r in practice['rows']:
                if r['i']%4!=slot:
                    continue
                p,t = cases[r['id'],r['leg']]
                obs,won,ticks = replay(a,res,env,roi,p,t,r,ready)
                velocity = public.measure(arm,shift,obs)
                rows.append(dict(i=r['i'],leg=r['leg'],id=r['id'],obs=obs,won=won,ticks=ticks,
                     velocity=velocity.tolist() if velocity is not None else None))
                print(slot,len(rows),r['id'],r['leg'],won==r['legal'],velocity is not None,flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-begin,
         pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
