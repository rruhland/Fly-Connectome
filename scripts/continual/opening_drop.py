"""CL352. Exact first offers with altered table and post-bounce teacher controls."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import active_surfaces as study
from .active_surfaces import game,center,digest,_read,_write

ROOT = Path('artifacts/cl352_opening_drop')
ROLES = ('last','frozen','ordinary','teacher','crossing')


def cases(files):
    series = []
    for k,index in (('last',0),('frozen',2)):
        path = study.ROOT/k/f'live-{index}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(p)==v for p,v in d['pins'].items())
        series.append(d['games'])
    for i,(g,frozen) in enumerate(zip(*series,strict=True)):
        level = study.LEVELS[i]
        if level==24:
            continue
        p,b = [next(p for p in z['points'] if p['offers']) for z in (g,frozen)]
        r, = g['requests']
        cue = r['tick']-sum(len(v['obs']) for v in g['points'][:p['point_index']])
        assert p['card']==b['card'] and p['obs'][:cue+1]==b['obs'][:cue+1]
        assert p['actions'][:cue]==b['actions'][:cue]
        assert cue<p['placements']['delivered'][0]['near_bounce']['step']
        yield level,p,b,r,cue


def options(player,p,b,r,cue):
    _,x,q,ref = p['obs'][cue]
    h = dict(x=x,q=q,ref=ref)
    bank = player.bank
    f,d = game.policy.table.forecast(bank,h)
    tick,y = game.motor.cam.measurement([v[1] for v in p['obs'][cue:]])
    one = study.Estimates('last')
    one.write(f,d,y,None)
    _,estimate = one.read(f,d)
    commands = []
    for role in ROLES:
        theta = dict(last=np.asarray(r['estimate']),frozen=np.zeros(2),ordinary=np.zeros(2),
                     teacher=estimate,crossing=estimate)[role]
        adjusted = y if role=='crossing' else f+d@theta
        aim,v,t = game.policy.request(bank,player.arm,h,f,adjusted,theta,'empirical',r['sign'])
        delta = center.motor.change(player.arm,player.shift,adjusted,aim,v,t,bank.limits,r['sign'])[-1]
        u = game.policy.movement(bank,aim+delta[:5],v,t+delta[5],ref)
        if role in ('last','frozen'):
            original = p if role=='last' else b
            contact = original['placements']['delivered'][0]['near_contact']
            stop = min(46,(contact['step'] if contact else len(original['actions']))-cue)
            np.testing.assert_array_equal(u[:stop],np.array(original['actions'][cue:cue+stop])[:,:5])
        commands.append(u)
    return np.stack(commands),tick


def branch(a,w,p,cue,level,u):
    trace = []
    with study.material(a,level,trace):
        a.launch(p['shot'],card=p['card'])
        a.partner.reset(seed=p['card']['seed'])
        for cmd in p['actions'][:cue]:
            _,_,done,limit,_ = a.exchange(np.asarray(cmd),w.W.motor.MP.FAR_COMMAND)
            assert not done and not limit
        np.testing.assert_array_equal(a.joints[:5],p['obs'][cue][2])
        assert w.digest_json(a.events)==w.digest_json([e for e in p['events'] if e['step']<=cue])
        start = len(a.events)
        for i in range(180):
            cmd = np.r_[u[i],0.] if i<len(u) else np.zeros(6)
            _,_,done,limit,_ = a.exchange(cmd,w.W.motor.MP.FAR_COMMAND)
            assert not limit
            events = a.events[start:]
            if done or any(e['kind']=='legal_return' and e['side']==1 for e in events):
                return events
        raise RuntimeError('unresolved offer')


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    files = {ROOT/'PROTOCOL.md',Path(__file__),plan,body.MODEL,game.motor.BANK,center.motor.forecast.optics.gap.DATA}
    stand = game.cap.opening.live.base.stand
    files.update(Path(k.__file__) for k in (w,w.N,w.W,far,stand,game.cap.opening,w.G.S.C.speed,body,study,center,
          center.motor,center.motor.job,center.motor.forecast,game,game.policy,game.policy.servo,game.motor,
          game.motor.path,game.motor.cam,game.policy.table,game.policy.flight,game.policy.control))
    player = center.Player(body.Arm(),True)
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        for level,p,b,r,t in list(cases(files))[slot::4]:
            u,tick = options(player,p,b,r,t)
            assert np.max(abs(u))<=.8
            events = [branch(a,w,p,t,24 if role=='ordinary' else level,u[j]) for j,role in enumerate(ROLES)]
            rows.append(dict(launch=p['card']['id'],u=u.tolist(),events=events,tick=tick,level=level))
            print(slot,len(rows),flush=True)
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
