"""CL429. Replay the first public opportunity with and without transport delay."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import shared_frames as source
from .shared_frames import play,game,skill,SCHEDULE,digest,_read,_write

ROOT = Path('artifacts/cl429_first_response')
ROLES = ('actual','instant','known','none')


def branch(a,w,p,t,issued,actual):
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    for i in range(t):
        _,_,end,cap,_ = a.exchange(np.array(p['actions'][i]),w.W.motor.MP.FAR_COMMAND)
        assert not end and not cap
    np.testing.assert_array_equal(a.joints[:5],p['obs'][t][2])
    old = [v for v in p['events'] if v['step']<=t]
    assert w.digest_json(a.events)==w.digest_json(old)
    n = len(old)
    for j in range(180):
        u = issued[j] if j<len(issued) else np.zeros(5)
        assert np.max(abs(u))<=.8
        _,_,done,limit,_ = a.exchange(np.r_[u,0.],w.W.motor.MP.FAR_COMMAND)
        assert not limit
        events = a.events[n:]
        paid = next((e for e in events if e['kind']=='legal_return' and e['side']==1),None)
        if paid or done:
            break
    else:
        raise RuntimeError('No outcome')
    if actual:
        assert w.digest_json(events)==w.digest_json(p['events'][n:n+len(events)])
    return dict(hit=any(e['kind']=='contact' and e['side']==1 for e in events),
                legal=bool(paid),events=events,n=j+1)


def compare(a,w,m,train,i,g):
    r = g['requests'][0]
    offset = 0
    for p in g['points']:
        if p['offers']:
            break
        assert p['reason']=='no_playable_feed' and not p['closing_count']
        offset += len(p['obs'])
    assert p['offers']
    delay = SCHEDULE[i//4]
    t = r['tick']-delay-offset
    assert 0<t<len(p['actions']) and r['sign']==(-1,1)[i%2]
    _,x,q,ref = p['obs'][t]
    assert x is not None and not np.any(p['actions'][t:t+delay])
    f,u = play.prior.prior.read(m.observer,train,dict(x=x),r['sign'])
    assert r['clock']==f[2]*60.
    def movement(age):
        rates = skill.timing.repay(u,60*f[2],age)
        return skill.interface.quantize(np.array(ref),m.limits,rates)
    hold = np.zeros((delay,5))
    actual = np.array(p['actions'][t:t+180])[:,:5]
    actions = [actual,movement(0),np.vstack((hold,movement(delay))),np.vstack((hold,movement(0)))]
    outcomes = {k:branch(a,w,p,t,v,k=='actual') for k,v in zip(ROLES,actions,strict=True)}
    assert outcomes['actual']['legal']==bool(g['returns'])
    if not delay:
        assert outcomes['instant']==outcomes['known']==outcomes['none']
    return dict(i=i,id=p['card']['id'],t=t,forecast=f.tolist(),delay=delay,outcomes=outcomes)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    src = source.ROOT/'carry/live-0.json.gz'
    d = _read(src)
    assert all(digest(k)==v for k,v in d['pins'].items())
    plan = w.G.S.C.NEAR.source.PLAN
    files = {ROOT/'PROTOCOL.md',src,plan,Path(__file__)}
    stand = game.game.cap.opening.live.base.stand
    files.update(Path(m.__file__) for m in (source,play,game,game.game,game.game.cap.opening,skill,
        skill.timing,skill.interface,play.fit,play.prior.prior,play.prior.prior.motor,stand,w,w.W,w.G.S.C.speed,w.N,far))
    ready = _read(plan)['ready']
    ids,k,u = play.fit.load(files)
    train = k[::16],u[::16]
    m = game.game.motor.Motor(False)
    files.add(game.game.motor.BANK)
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for i in range(slot,16,4):
            row = compare(a,w,m,train,i,d['games'][i])
            assert row['id'] not in ids[:,0]
            rows.append(row)
            print(i,[int(o['legal']) for o in row['outcomes'].values()],flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
