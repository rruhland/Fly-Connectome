"""CL1511. Test whether a single changed lesson remains decisive at ±1 mm."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np

from . import fault_reissue as trial
from .fault_reissue import bench,previous,source,cost

ROOT = Path('artifacts/cl1511_fault_stability')
HEIGHTS = (0.,-.001,.001)
ARMS = ('carry','omit')


def stable(rows):
    assert [r['height'] for r in rows]==list(HEIGHTS)
    return {k:all(r[k]['legal'] and not r[m]['legal'] for r in rows)
            for k,m in zip(ARMS,ARMS[::-1])}


def respond(a,res,env,roi,ready,p,at,agent,fraction,dz):
    camera,rig,stride,lo,hi = res
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    ref = np.array(ready)
    paid = False
    motions = []
    exit_speed = None
    when = None
    for t in range(at+180):
        q = a.joints.copy()
        _,x,*_ = sensor.step(t,camera,q)
        x = None if x is None else x.tolist()
        if t<=at:
            assert [paid,x,q[:5].tolist(),ref[:5].tolist()]==p['obs'][t]
        if t<at:
            u = np.asarray(p['actions'][t])
        else:
            if t==at:
                with patch.object(agent.player.response,'choose',return_value=fraction):
                    cmd = agent.step(paid,x,q,ref)
                assert agent.requests[-1]['tick']==at and agent.player.selected==fraction
                before_z = float(a.ball[2])
                a.ball[2] += dz
                assert a.ball[2]==before_z+dz
            else:
                cmd = agent.step(paid,x,q,ref)
            u = np.r_[cmd,0.]
            motions.append([q[:5].tolist(),cmd.tolist()])
        assert np.max(np.abs(u))<=.8
        ref = np.clip(ref+stride*u,lo,hi)
        before = len(a.events)
        _,_,done,limit,_ = a.exchange(u,env.S.MP.FAR_COMMAND)
        assert not limit
        events = a.events[before:]
        paid = any(e['kind']=='legal_return' and e['side']==1 for e in events)
        if t>=at:
            for e in events:
                if e['kind']=='contact' and e['side']==1 and when is None:
                    when = 60*e['time']-at
                if e['kind']=='separation' and when is not None and exit_speed is None:
                    exit_speed = e['velocity']
            if done or paid:
                return dict(legal=paid,time=when,exit=exit_speed,fraction=fraction,steps=len(motions),trajectory=motions)
    raise RuntimeError('Unresolved replay')


def run(slot):
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi,tt1065_rotary_transfer as body
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    prior = trial.ROOT/'results.json'
    log = json.loads(prior.read_text())
    assert all(cost.prior.digest(p)==h for p,h in log['pins'].items())
    files = set(map(Path,log['pins']))|{prior,Path(__file__),ROOT/'PROTOCOL.md'}
    selected = [r for i in range(4) for r in json.loads((trial.ROOT/f'case-{i}.json').read_text())['rows']
                if r['arms']['carry']['legal']!=r['arms']['omit']['legal']]
    assert len(selected)==4
    base = selected[slot]
    game = base['game']
    data = bench.base._read(trial.INPUT)
    stand = bench.game.game.cap.opening.live.base.stand
    ready = bench.base._read(env.S.C.NEAR.source.PLAN)['ready']
    results = []
    with (patch.object(bench.prior,'DECK',source.DECK),bench.context(source.Rally),
          stand.arena_context()):
        env.S.C.worker([core])
        a,res = env.S.M.WORLD[0]
        bench.game.game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        player = bench.game.player(body.Arm(),'carry')
        with (patch.object(witness.N,'S',far),witness.N.course(a),env.S.C.NEAR.local.partner.enabled([]),
              previous.response(a,source.LEVELS[game])):
            for i,j,p,t,agent,levels,reading in trial.prefixes(player,data['games'],game%4):
                if (i,j)!=(game,base['leg']):
                    continue
                assert t==base['at'] and reading==base['read']
                for dz in HEIGHTS:
                    motions = {k:respond(a,res,env,roi,ready,p,t,deepcopy(agent),levels[k],dz) for k in ARMS}
                    n,info = trial.measure(motions,res[2])
                    if not dz:
                        for k in ARMS:
                            orig = base['arms'][k]
                            assert all(orig[z]==info[k][z] for z in ('legal','sha256','fraction'))
                    results.append(dict(height=dz,common=n,**info))
                    print(game,j,dz,[info[k]['legal'] for k in ARMS],flush=True)
                break
    doc = dict(game=game,id=base['id'],leg=base['leg'],cases=results,stable=stable(results),
               cpu=process_time(),pins=previous.practice.pins(files))
    with (ROOT/f'case-{slot}.json').open('x') as out:
        json.dump(doc,out,allow_nan=False,indent=2)
        out.write('\n')


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
