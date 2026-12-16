"""CL365. Future-informed native intervention on CL364 paths, offline only."""
import os
import sys
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import posture_paths as paths
from .posture_paths import _read,_write,digest,stand,study,audit

ROOT = Path('artifacts/cl365_recovery_teacher')
ROLES = ('original','cue','early')


def eligible(r):
    c = r['checks']['free']
    return c['path'] and not c['positive']


def cases(files):
    low = [r for r in paths.load(files,paths.ROOT/'results.json.gz')['rows'] if r['group']=='low']
    assert len(low)==19 and sum(map(eligible,low))==9
    for i,role in enumerate(('center','frozen')):
        games = paths.load(files,audit.job.game.ROOT/role/f'live-{i}.json.gz')['games']
        for r in low:
            if r['player']==role and eligible(r):
                g, = [g for g in games if g['points'][0]['card']['id']==r['launch']]
                p, = g['points']
                j = r['leg']
                assert j>0 and r['cue']==g['requests'][j]['tick']
                yield r,p,g['requests'][j-1]['recovery']


def command(q,v,remaining,ref,limits):
    stride,lo,hi = limits
    target = q+np.clip(3.-remaining,-3.,1.)*v
    u = np.clip((target-ref)/stride,-.8,.8)
    return u,np.clip(ref+stride*u,lo,hi)


def event(events,kind,side,index):
    return next((e for i,e in enumerate(e for e in events if e['kind']==kind and e.get('side')==side)
                 if i==index),None)


def branch(a,w,guard,limits,p,r,early,role):
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    j = r['leg']
    start = early if role=='early' else r['cue']
    assert early<r['cue'] and event(p['events'],'contact',1,j-1)['step']<=early
    for cmd in p['actions'][:start]:
        _,_,done,limit,_ = a.exchange(np.asarray(cmd),w.W.motor.MP.FAR_COMMAND)
        assert not done and not limit
    np.testing.assert_array_equal(a.joints[:5],p['obs'][start][2])
    assert w.digest_json(a.events)==w.digest_json([e for e in p['events'] if e['step']<=start])
    f = r['fits']['free']
    q = np.asarray(f['q'])
    v = np.asarray(f['v'])*np.clip(f['need']/max(f['speed'],1.e-10),0.,1.)
    at = f['clock']+r['cue']
    ref = np.asarray(p['obs'][start][3])[:5]
    blocked,track,actions = [],[],[]
    for t in range(start,r['cue']+180):
        if role=='original':
            cmd = np.asarray(p['actions'][t])
        else:
            u,ref = command(q,v,at-t,ref,limits)
            cmd = np.r_[u,0.]
        actions.append(cmd.tolist())
        _,_,done,limit,_ = a.exchange(cmd,w.W.motor.MP.FAR_COMMAND)
        assert not limit
        for left,right,gap in guard.violations(a.data,update=False):
            blocked.append([t+1,left,right,float(gap)])
        if abs(t+1-at)<=3:
            track.append(dict(t=t+1,q=a.joints[:5].tolist(),error=float(np.max(abs(a.joints[:5]-q-(t+1-at)*v)))))
        paid = event(a.events,'legal_return',1,j+1)
        if done or paid:
            break
    else:
        raise RuntimeError('unresolved')
    same = all(event(p['events'],k,-1,j) is not None and w.digest_json(event(a.events,k,-1,j))==
               w.digest_json(event(p['events'],k,-1,j)) for k in ('contact','legal_return'))
    hit = event(a.events,'contact',1,j)
    if role=='original':
        assert same and bool(paid)==r['legal'] and bool(hit)==r['contact'], (same,paid,hit,j,r['launch'],r['legal'],r['contact'])
        assert w.digest_json(a.events)==w.digest_json([e for e in p['events'] if e['step']<=t+1])
    return dict(start=start,at=at,same=same,hit=hit,paid=paid,blocked=blocked,track=track,
                actions=actions,events=[e for e in a.events if e['step']>start])


def run(index):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    from scripts.experimental import tt29_arm_clearance as clearance
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[index]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    game = study.game
    files = {ROOT/'PROTOCOL.md',Path(__file__),plan,body.MODEL,game.motor.BANK}
    files.update(Path(m.__file__) for m in (paths,audit,study,game,game.motor,stand,clearance,w,w.N,w.W,far,
                  w.G.S.C.speed,game.cap.opening,body,w.G.S.C.NEAR.local.partner))
    limits = game.motor.Motor(False).limits[:,:5]
    rows = []
    with (stand.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        game.cap.opening.geometry(a.model,'stock')
        guard = clearance.ArmClearance(a.model)
        a.max_steps = 1000000
        for r,p,early in list(cases(files))[index::4]:
            trials = {k:branch(a,w,guard,limits,p,r,early,k) for k in ROLES}
            rows.append(dict(player=r['player'],launch=r['launch'],leg=r['leg'],trials=trials))
            print(index,r['launch'],[(v['same'],bool(v['hit']),bool(v['paid']),len(v['blocked'])) for v in trials.values()],flush=True)
    _write(ROOT/f'case-{index}.json.gz',dict(cpu=process_time()-start,rows=rows,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))
