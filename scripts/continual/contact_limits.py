"""CL332. Per-tick task redistribution at the original public cues."""
from pathlib import Path
from time import process_time,perf_counter_ns
from unittest.mock import patch
import os
import sys
import numpy as np
from . import free_joints as local
from .free_joints import game,source,policy,motor,_read,_write,digest

ROOT = Path('artifacts/cl332_contact_limits')


def goal(actor,arm,h,r):
    f,d = policy.table.forecast(actor,h)
    theta = np.array(r['estimate'])
    result = policy.request(actor,arm,h,f,f+d@theta,theta,'empirical',r['sign'])
    assert result[2]==r['clock']
    return result


def command(arm,limits,q,ref,target,i):
    aim,v,clock = target
    if i>=min(46,int(np.ceil(clock+2))):
        return np.zeros(5)
    stride,low,high = limits[:,:5]
    h = clock-i-2.
    requested = v+(aim-ref-h*v)*(2./max(2.,h+1.))
    lo,hi = np.maximum(low-ref,-.8*stride),np.minimum(high-ref,.8*stride)
    if np.all((requested>=lo)&(requested<=hi)):
        return np.clip(requested/stride,-.8,.8)
    n = arm.pose(q)[0,3:]
    jac = arm.tangent(q)
    task = np.vstack([n@jac[:3],local.RADIUS*jac[3:]])
    return np.clip(local.distribute(task,requested,lo,hi)/stride,-.8,.8)


def trial(a,w,actor,arm,p,r,factual):
    cue = r['tick']
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    for u in p['actions'][:cue]:
        _,_,done,limit,_ = a.exchange(np.array(u),w.W.motor.MP.FAR_COMMAND)
        assert not done and not limit
    assert w.digest_json(a.events)==w.digest_json([e for e in p['events'] if e['step']<=cue])
    h = factual['h']
    assert p['obs'][cue][1:]==[h['x'],h['q'],h['ref']]
    np.testing.assert_array_equal(a.joints[:5],h['q'])
    stride,low,high = actor.limits[:,:5]
    ref = np.array(h['ref'])
    target = goal(actor,arm,h,r)
    history = []
    start = len(a.events)
    for i in range(180):
        q = a.joints[:5].copy()
        t = perf_counter_ns()
        u = command(arm,actor.limits,q,ref,target,i)
        history.append([q.tolist(),u.tolist(),perf_counter_ns()-t])
        ref = np.clip(ref+stride*u,low,high)
        _,_,done,limit,_ = a.exchange(np.r_[u,0.],w.W.motor.MP.FAR_COMMAND)
        assert not limit
        events = a.events[start:]
        won = any(e['kind']=='legal_return' and e['side']==1 for e in events)
        if won or done:
            break
    else:
        raise RuntimeError('Unresolved shot')
    return dict(history=history,events=events)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[-2+slot]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    src = game.ROOT/f'live-{slot}.json.gz'
    files = {ROOT/'PROTOCOL.md',Path(__file__),src,plan,motor.BANK,body.MODEL}
    files.update(Path(o.__file__) for o in (local,source,w,w.G.S.C.speed,w.N,far,body,policy,policy.servo,motor))
    data = _read(src)
    ready = _read(plan)['ready']
    stand = game.cap.opening.live.base.stand
    actor,arm = motor.Motor(False),body.Arm()
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for k in (2*slot,2*slot+1):
            pair = source.ROOT/f'case-{k}.json.gz'
            files.add(pair)
            orig = _read(pair)
            for entry in (data,orig):
                assert all(digest(f)==v for f,v in entry['pins'].items())
            games = data['games'][k%2::2]
            entries = [(g['points'][0],r) for g in games for r in g['requests']]
            for (p,r),row in zip(entries,orig['rows'],strict=True):
                assert row['request']==r and row['launch']==p['card']['id']
                branch = trial(a,w,actor,arm,p,r,row['trials'][0])
                rows.append(dict(launch=row['launch'],leg=row['leg'],**branch))
                print(slot,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
