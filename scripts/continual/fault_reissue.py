"""CL1509. Intervene on a single optical lesson in a full native prefix."""
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import reciprocal_transfer as source, impact_speed_trials as cost
from .reciprocal_transfer import previous,bench

ROOT = Path('artifacts/cl1509_fault_reissue')
INPUT = source.ROOT/'carry/live-0.json.gz'
ARMS = ('carry','omit','latest','half')


def choices(prior,reading,actual):
    x = prior if reading is None else source.coordinate(reading['ratio'])
    expected = prior+(x-prior)*(2./3.)
    assert actual==expected
    return dict(carry=actual,omit=prior,latest=x,half=.5)


def prefixes(player,games,slot):
    for i,g in enumerate(games):
        point, = g['points']
        player.begin((-1,1)[i%2])
        player.point()
        requested = {r['tick']:j for j,r in enumerate(g['requests'][:2])}
        for t,(o,u) in enumerate(zip(point['obs'],point['actions'],strict=True)):
            if t in requested and i%4==slot:
                j = requested[t]
                r = g['requests'][j]['revision']
                levels = choices(player.player.response.fraction,r['impact'],r['selected'])
                yield i,j,point,t,deepcopy(player),levels,r['impact']
            paid,x,q,ref = o
            act = player.step(paid,x,np.asarray(q),np.asarray(ref))
            np.testing.assert_array_equal(np.r_[act,0.],u)
        assert player.requests==g['requests']


def attempt(a,res,env,roi,ready,p,at,agent,blend,original):
    camera,rig,stride,lo,hi = res
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    ref = np.array(ready)
    paid = False
    motions = []
    delta = None
    contact = False
    for t in range(at+180):
        q = a.joints.copy()
        _,x,*_ = sensor.step(t,camera,q)
        x = None if x is None else x.tolist()
        if original or t<=at or delta is None:
            assert [paid,x,q[:5].tolist(),ref[:5].tolist()]==p['obs'][t]
        if t<at:
            u = np.asarray(p['actions'][t])
        else:
            if t==at:
                with patch.object(agent.player.response,'choose',return_value=blend):
                    cmd = agent.step(paid,x,q,ref)
                assert agent.requests[-1]['tick']==at and agent.player.selected==blend
            else:
                cmd = agent.step(paid,x,q,ref)
            u = np.r_[cmd,0.]
            if delta is None and u.tolist()!=p['actions'][t]:
                delta = t-at
                assert not original
            motions.append([q[:5].tolist(),cmd.tolist()])
        assert np.max(np.abs(u))<=.8
        ref = np.clip(ref+stride*u,lo,hi)
        before = len(a.events)
        _,_,done,limit,_ = a.exchange(u,env.S.MP.FAR_COMMAND)
        assert not limit
        events = a.events[before:]
        paid = any(e['kind']=='legal_return' and e['side']==1 for e in events)
        if t>=at:
            contact |= any(e['kind']=='contact' and e['side']==1 for e in events)
            if done or paid:
                return dict(legal=paid,contact=contact,first=delta,steps=len(motions),
                            fraction=blend,trajectory=motions)
    raise RuntimeError('Unresolved intervention')


def measure(arms,stride):
    n = min(a['steps'] for a in arms.values())
    assert n>=5
    out = {}
    for key,a in arms.items():
        values = np.array(a['trajectory'])
        q,u = values[:n].transpose(1,0,2)
        info = {k:v for k,v in a.items() if k!='trajectory'}
        info.update(sha256=sha256(values.tobytes()).hexdigest(),
                    issued=cost.movement(u[:-1]*stride[:5]),measured=cost.movement(np.diff(q,axis=0)))
        out[key] = info
    return n,out


def run(slot):
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    data = bench.base._read(INPUT)
    assert all(bench.prior.digest(k)==h for k,h in data['pins'].items())
    files = set(map(Path,data['pins']))|{Path(__file__),INPUT,source.DECK,ROOT/'PROTOCOL.md',
             Path(source.__file__),Path(cost.__file__),Path(cost.prior.__file__)}
    stand = bench.game.game.cap.opening.live.base.stand
    ready = bench.base._read(env.S.C.NEAR.source.PLAN)['ready']
    rows = []
    with (patch.object(bench.prior,'DECK',source.DECK),bench.context(source.Rally),
          stand.arena_context()):
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        bench.game.game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        player = bench.game.player(body.Arm(),'carry')
        with patch.object(witness.N,'S',far),witness.N.course(a),env.S.C.NEAR.local.partner.enabled([]):
            for i,j,p,t,agent,levels,reading in prefixes(player,data['games'],slot):
                cache,arms = {},{}
                with previous.response(a,source.LEVELS[i]):
                    for key,fraction in levels.items():
                        if fraction not in cache:
                            cache[fraction] = attempt(a,res,env,roi,ready,p,t,deepcopy(agent),fraction,key=='carry')
                        arms[key] = cache[fraction]
                assert arms['carry']['legal']==(j<data['games'][i]['returns'])
                n,info = measure(arms,res[2])
                rows.append(dict(game=i,id=p['card']['id'],leg=j,at=t,read=reading,common=n,arms=info))
                print(i,j,[(v['legal'],v['first']) for v in info.values()],flush=True)
    record = dict(rows=rows,cpu=process_time(),pins=previous.practice.pins(files))
    with (ROOT/f'case-{slot}.json').open('x') as out:
        json.dump(record,out,allow_nan=False)
        out.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
