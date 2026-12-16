"""CL313. Causal physical contrasts at CL312's actual public cues."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import unassisted as game
from .unassisted import policy,motor,digest,_read,_write

ROOT = Path('artifacts/cl313_game_contrast')
ROLES = ('actual','speed','slower','up','down','both','recover')


def request(actor,arm,h,r,role):
    f,d = policy.table.forecast(actor,h)
    theta = np.array(r['estimate'])
    adjusted = f+d@theta
    aim,rate,clock = policy.request(actor,arm,h,f,adjusted,theta,'empirical',r['sign'])
    path,bank = motor.path,actor.params
    j,q,_ = path.retrieve(bank,adjusted,np.r_[h['q'],h['ref']],'metric')
    if role in ('speed','slower','both'):
        rate += (-1 if role=='slower' else 1)*policy.control.adjustment(bank,j,adjusted,arm)[1]
    if role in ('up','down','both'):
        x,v,_ = path.project(adjusted,bank['x'][[j],1])
        requested = policy.flight.goal(x[0],r['sign'],'gravity')-v[0]
        requested[2] += -.5 if role=='down' else .5
        requested /= np.linalg.norm(requested)
        n = arm.pose(q)[0,3:]
        n *= np.sign(n[1])
        shift = bank['readout'][j,:,3:]@(requested-n*(n@requested))
        aim = q+np.clip(shift[:5],-1.5*path.SCALES[:5],1.5*path.SCALES[:5])
    return policy.movement(actor,aim,rate,clock,h['ref'])


def branch(a,w,actor,arm,ready,p,r,leg,role):
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    cue = r['tick']
    stride,lo,hi = actor.limits[:,:5]
    ref = np.array(ready[:5])
    held = ref.copy()
    paid = [e['step'] for e in p['events'] if e['kind']=='legal_return' and e['side']==1]
    for t in range(cue):
        u = np.array(p['actions'][t])
        if role=='recover' and leg and t>=paid[leg]:
            u[:5] = np.clip((held-ref)/stride,-.8,.8)
        ref = np.clip(ref+stride*u[:5],lo,hi)
        _,_,done,limit,_ = a.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not done and not limit
    _,x,q,oldref = p['obs'][cue]
    if role!='recover' or not leg:
        np.testing.assert_array_equal(a.joints[:5],q)
        np.testing.assert_array_equal(ref,oldref)
    factual = [e for e in p['events'] if e['step']<=cue]
    assert w.digest_json(a.events)==w.digest_json(factual)
    h = dict(x=x,q=a.joints[:5].tolist(),ref=ref.tolist())
    u = request(actor,arm,h,r,role)
    assert abs(u).max()<=.8
    if role=='actual':
        count = min(len(p['actions'])-cue,len(u))
        np.testing.assert_array_equal(u[:count],np.array(p['actions'])[cue:cue+count,:5])
    start = len(a.events)
    for i in range(180):
        cmd = np.r_[u[i],0.] if i<len(u) else np.zeros(6)
        _,_,done,limit,_ = a.exchange(cmd,w.W.motor.MP.FAR_COMMAND)
        assert not limit
        events = a.events[start:]
        won = next((e for e in events if e['kind']=='legal_return' and e['side']==1),None)
        if won or done:
            break
    else:
        raise RuntimeError('unresolved shot')
    hit = any(e['kind']=='contact' and e['side']==1 for e in events)
    side = (1 if won['location'][0]>=0 else -1) if won else 0
    if role=='actual':
        assert bool(won)==(leg+1<len(paid))
        assert w.digest_json(events)==w.digest_json(p['events'][start:start+len(events)])
    return dict(role=role,h=h,u=u.tolist(),events=events,hit=hit,side=side)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    src = game.ROOT/f'live-{slot//2}.json.gz'
    files = {ROOT/'PROTOCOL.md',Path(__file__),src,plan,Path(w.G.S.C.speed.__file__)}
    data = _read(src)
    assert all(digest(p)==v for p,v in data['pins'].items())
    ready = _read(plan)['ready']
    stand = game.cap.opening.live.base.stand
    actor,arm = motor.Motor(False),body.Arm()
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for g in data['games'][slot%2::2]:
            p, = g['points']
            for j,r in enumerate(g['requests']):
                trials = [branch(a,w,actor,arm,ready,p,r,j,k) for k in ROLES]
                rows.append(dict(leg=j,launch=p['card']['id'],request=r,trials=trials))
                print(slot,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
