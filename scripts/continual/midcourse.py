"""CL329. Can an ongoing joint movement recover from a wrong command map?"""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import forward_coordination as motor,active_switch_trials as trial
from .active_switch_trials import game,digest,_read,_write

ROOT = Path('artifacts/cl329_midcourse')


def choose(model,q,issued,limits,stored):
    assert 2<=len(issued)==len(q)-1
    refs = motor.reconstruct(np.stack([motor.EYE,stored]),issued,q[0],limits)
    predictions = motor.forecast(model,q,refs,'carry')
    errors = ((predictions-q[2:].ravel())**2).mean(1)
    return int(np.argmin(errors)),errors.tolist()


def reset_ref(mapping,issued,q0,limits):
    ref = q0.copy()
    stride,lo,hi = limits[:,:5]
    for u in issued:
        ref = np.clip(ref+stride*np.clip(mapping@u,-.8,.8),lo,hi)
    return ref


def archive(agent,games):
    for i,g in enumerate(games[:8]):
        agent.begin((-1,1)[i%2])
        for p in g['points']:
            agent.point()
            for (receipt,x,q,_),sent in zip(p['obs'],p['issued'],strict=True):
                np.testing.assert_array_equal(agent.step(receipt,x,q),sent)
        assert agent.requests==g['requests']
    return agent.estimate.memory.read()


def branch(a,w,agent,g,actual,stored,role,delay):
    p, = g['points']
    r = g['requests'][0]
    cue = r['tick']
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    for u in p['actions'][:cue]:
        _,_,done,limit,_ = a.exchange(np.array(u),w.W.motor.MP.FAR_COMMAND)
        assert not done and not limit
    paid,x,before,_ = p['obs'][cue]
    np.testing.assert_array_equal(a.joints[:5],before)
    q0 = motor.sensor.encoder(a.joints[:5])
    h = dict(q=q0,ref=q0,x=x)
    aim,rate,clock = motor.target(agent.player,agent.arm,h,r['sign'])
    assert clock==r['clock'] and delay<clock
    limits = agent.player.limits
    stride,lo,hi = limits[:,:5]
    ref = q0.copy()
    mapping = np.array(r['transform'])
    inverse = np.linalg.inv(mapping)
    sent,obs = [],[]
    start = len(a.events)
    for i in range(180):
        q = motor.sensor.encoder(a.joints[:5])
        obs.append(q)
        if i==delay and role!='factual':
            mapping = dict(original=motor.EYE,stored=stored,supplied=actual)[role]
            inverse = np.linalg.inv(mapping)
            ref = reset_ref(mapping,sent,q0,limits)
        if i<min(46,int(np.ceil(clock+2))):
            wanted = agent.servo.step(q,ref,aim,rate,clock-i)[0]
            u = np.clip(inverse@wanted,-.8,.8)
            ref = np.clip(ref+stride*np.clip(mapping@u,-.8,.8),lo,hi)
        else:
            u = np.zeros(5)
        if i<delay or role=='factual':
            np.testing.assert_array_equal(u,p['issued'][cue+i])
            np.testing.assert_array_equal(a.joints[:5],p['obs'][cue+i][2])
        sent.append(u)
        _,_,done,limit,_ = a.exchange(np.r_[np.clip(actual@u,-.8,.8),0.],w.W.motor.MP.FAR_COMMAND)
        assert not limit
        events = a.events[start:]
        won = any(e['kind']=='legal_return' and e['side']==1 for e in events)
        if won or done:
            break
    else:
        raise RuntimeError('Unresolved return')
    if role=='factual':
        assert won==(g['returns']>0)
        assert w.digest_json(events)==w.digest_json(p['events'][start:start+len(events)])
    return dict(sent=np.array(sent).tolist(),enc=np.array(obs).tolist(),events=events,won=won)


def evaluate(a,w,agent,g,actual,stored,normal):
    base = branch(a,w,agent,g,actual,stored,'factual',0)
    trials = dict(factual=base)
    records = []
    for t in (0,6,12):
        for role in ('original','stored','supplied'):
            key = role+str(t)
            trials[key] = branch(a,w,agent,g,actual,stored,role,t)
        ids = dict(supplied='supplied',recall='original' if normal else 'stored',
                   original='original',stored='stored')
        errors = None
        if t:
            selected,errors = choose(agent.estimate.memory.model,np.array(base['enc'][:t+1]),
                                     np.array(base['sent'][:t]),agent.player.limits,stored)
            ids['public'] = ('original','stored')[selected]
            for role in ('original','stored'):
                np.testing.assert_array_equal(trials[role+str(t)]['enc'][:t+1],base['enc'][:t+1])
        records.append(dict(t=t,keys=ids,errors=errors,
                            wins={k:trials[v+str(t)]['won'] for k,v in ids.items()}))
    return dict(launch=g['points'][0]['card']['id'],normal=normal,records=records,trials=trials)


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    src = trial.ROOT/f'live-{slot%2}.json.gz'
    files = {Path(__file__),ROOT/'PROTOCOL.md',src,Path(w.G.S.C.speed.__file__)}
    data = _read(src)
    assert all(digest(k)==v for k,v in data['pins'].items())
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    stand = game.cap.opening.live.base.stand
    _,agent = trial.prepare(body.Arm(),files,slot%2,True)
    stored = archive(agent,data['games'])
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for i in range(8+slot//2,16,2):
            sign = trial.setting(slot%2,i)
            rows.append(evaluate(a,w,agent,data['games'][i],trial.job.interface(sign),stored,sign==0))
            print(slot,i,flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,stored=stored.tolist(),
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
