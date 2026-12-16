"""CL345. Causal native test of the public speed forecast at six ticks."""
from pathlib import Path
from time import process_time
import sys
import os
from unittest.mock import patch
import numpy as np
from . import drive_prediction as learn,phase_drive_probe as phase
from .drive_prediction import study,motor,_read,_write,digest

ROOT = Path('artifacts/cl345_drive_intervention')
ROLES = ('original','adaptive','constant','raw','lag')


def examples(panel,files):
    data = study.ROOT/'frozen'/f'live-{panel}.json.gz'
    pred = learn.ROOT/'results.json'
    files.update((data,pred))
    live,est = _read(data),_read(pred)
    for d in (live,est):
        assert all(digest(f)==k for f,k in d['pins'].items())
    starts = [r for r in est['rows'][panel] if r['leg']==0]
    for g,row in zip(live['games'],starts,strict=True):
        p = next(p for p in g['points'] if p['offers'])
        r = g['requests'][0]
        cue = r['tick']-sum(len(k['obs']) for k in g['points'] if k['point_index']<p['point_index'])
        assert cue>=0 and row['id']==p['card']['id']
        assert row['decision']==cue+round(r['clock'])-6
        yield p,r,row,cue


def commands(actor,arm,p,r,row,t):
    _,x,q,ref = p['obs'][t]
    u,clock = phase.actions(actor,arm,dict(x=x,q=q,ref=ref),r['sign'])
    assert clock==r['clock']
    k = round(clock)-6
    np.testing.assert_array_equal(u[0,:k],np.array(p['actions'][t:t+k])[:,:5])
    def respond(key):
        amount = np.clip((row['want']-row['pred'][key])/.134,0.,1.)
        if amount==1.:
            return u[4]
        return np.clip(u[0]+amount*(u[4]-u[0]),-.8,.8)
    rates = np.stack([u[0],respond('adaptive'),u[4],respond('request'),u[1]])
    assert np.max(abs(rates))<=.8 and (rates[:4,:k]==rates[0,:k]).all()
    return rates


def replay(a,w,p,t,decision,u):
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    for action in p['actions'][:t]:
        _,_,done,limit,_ = a.exchange(np.array(action),w.W.motor.MP.FAR_COMMAND)
        assert not done and not limit
    assert w.digest_json(a.events)==w.digest_json([e for e in p['events'] if e['step']<=t])
    start = len(a.events)
    for i in range(180):
        if i==0 or t+i==decision:
            np.testing.assert_array_equal(a.joints[:5],p['obs'][t+i][2])
        cmd = np.r_[u[i],0.] if i<len(u) else np.zeros(6)
        _,_,done,limit,_ = a.exchange(cmd,w.W.motor.MP.FAR_COMMAND)
        assert not limit
        events = a.events[start:]
        won = next((e for e in events if e['kind']=='legal_return' and e['side']==1),None)
        if done or won:
            break
    else:
        raise RuntimeError('unresolved opening')
    return events


def outcome(events):
    hit = any(e['kind']=='contact' and e['side']==1 for e in events)
    won = next((e for e in events if e['kind']=='legal_return' and e['side']==1),None)
    velocity = next((list(e['velocity']) for e in events if e['kind']=='separation' and
                     e.get('collider')=='learner_racket'),None)
    return dict(hit=hit,side=(1 if won['location'][0]>=0 else -1) if won else 0,velocity=velocity)


def validate(record,p,r,row,t,u):
    np.testing.assert_array_equal(u,np.array(record['u'])[record['index']])
    values = [outcome(record['events'][j]) for j in record['index']]
    assert record['id']==row['id']
    delivered = p['placements']['delivered'][0]
    assert values[0]['hit']==(delivered['near_contact'] is not None)
    actual = outcome([e for e in p['events'] if e['step']>t])
    assert values[0]==actual and bool(actual['side'])==row['legal'],(values[0],actual,row['legal'])
    return values


def run(slot):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),ROOT/'PROTOCOL.md',plan,motor.BANK,body.MODEL}
    game = study.game
    stand = game.cap.opening.live.base.stand
    files.update(Path(o.__file__) for o in (w,w.N,w.W,far,w.G.S.C.speed,stand,body,game.cap,phase,
                 phase.actor,phase.actor.servo,phase.actor.flight,phase.actor.table,motor,motor.path,learn,study))
    actor,arm = motor.Motor(False),body.Arm()
    ready = _read(plan)['ready']
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for p,r,row,t in list(examples(slot//2,files))[slot%2::2]:
            u = commands(actor,arm,p,r,row,t)
            unique,index = np.unique(u,axis=0,return_inverse=True)
            events = [replay(a,w,p,t,row['decision'] if np.array_equal(v[:row['decision']-t],
                         u[0,:row['decision']-t]) else t,v) for v in unique]
            record = dict(id=row['id'],u=unique.tolist(),index=index.ravel().tolist(),events=events)
            validate(record,p,r,row,t,u)
            rows.append(record)
            print(slot,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
