"""CL339. Distinguish revisions that precede table contact from surface effects."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import os
import numpy as np
from . import game_contrast as native,outbound_recovery as source,impact_readout as flight
from .game_contrast import motor,game,policy,digest,_read,_write

ROOT = Path('artifacts/cl339_separate_surprises')
ROLES = ('actual','separate','reset','robust')


def transient(track):
    if len(track)<3 or track[2] is None:
        return np.zeros(6)
    a,b = track[0],track[2]
    if b[4]>=-.85 or b[1]<=motor.cam.PLANE or b[2]<=.78:
        return np.zeros(6)
    f,bounce = motor.cam.flight(a)
    g,second = motor.cam.flight(b)
    if bounce<=2/60 or not second:
        return np.zeros(6)
    g[2] += 2/60
    dv = b[4]-flight.flight(np.array(a[3:]),2/60)[1]
    return (g-f)*(dv**2/(dv**2+.16**2))


class Memory(policy.Stream):
    def __init__(self,method):
        super().__init__('reset' if method=='reset' else 'empirical')
        self.method = method

    def update(self,f,d,label,track):
        if self.method=='separate':
            label = label-transient(track)
        if self.method=='robust':
            scale = 1/np.sqrt(1+((label[2]-f[2])/.025)**2)
            self.memory.write(d*scale,(label-f)*scale)
        else:
            self.write(f,d,label,None)


def reconstruct(player,files):
    path = source.ROOT/'outbound'/'live-3.json.gz'
    files.add(path)
    data = _read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    models = [Memory(k) for k in ROLES]
    for i,g in enumerate(data['games']):
        p, = g['points']
        for j,r in enumerate(g['requests']):
            cue = r['tick']
            track = [v[1] for v in p['obs'][cue:]]
            f,d = policy.table.forecast(player,dict(x=track[0]))
            states = [m.read(f,d)[1].tolist() for m in models]
            np.testing.assert_array_equal(states[0],r['estimate'])
            label = motor.cam.measurement(track)
            if label is not None:
                k,y = label
                for m in models:
                    m.update(f,d,y,track[:k+1])
            if j==0 and i:
                yield p,r,states
    assert models[0].memory.n==data['games'][-1]['history']


class Fixed(policy.Stream):
    def __init__(self,theta):
        super().__init__('empirical')
        self.theta = np.asarray(theta)

    def read(self,f,design):
        return f+design@self.theta,self.theta


def opening(a,res,env,roi,w,arm,p,r,theta,method,ready):
    camera,rig,stride,lo,hi = res
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig,a.control_dt,False,camera)
    player = source.Rally(arm,True)
    player.player.memory = Fixed(theta)
    player.begin(r['sign'])
    player.point()
    ref = np.array(ready)
    history = []
    paid = False
    for i in range(300):
        q = a.joints.copy()
        _,x,*_ = sensor.step(i,camera,q)
        obs = [paid,None if x is None else x.tolist(),q[:5].tolist(),ref[:5].tolist()]
        u = np.r_[player.step(paid,obs[1],q,ref),0.]
        if method=='actual' or i<=r['tick']:
            assert p['obs'][i]==obs
        if method=='actual':
            np.testing.assert_array_equal(p['actions'][i],u)
        history.append([obs,u.tolist()])
        ref = np.clip(ref+stride*u,lo,hi)
        before = len(a.events)
        _,_,done,limit,_ = a.exchange(u,env.S.MP.FAR_COMMAND)
        assert not limit
        paid = any(e['kind']=='legal_return' and e['side']==1 for e in a.events[before:])
        if done or (paid and player.requests):
            break
    else:
        raise RuntimeError('unresolved opening')
    assert len(player.requests)==1 and player.requests[0]['tick']==r['tick']
    if method=='actual':
        assert w.digest_json(a.events)==w.digest_json(p['events'][:len(a.events)])
    won = next((e for e in a.events if e['kind']=='legal_return' and e['side']==1 and e['step']>r['tick']),None)
    return dict(role=method,history=history,events=list(a.events),
                side=(1 if won['location'][0]>=0 else -1) if won else 0)


def run(slot):
    from scripts.experimental import tt549_signed_onset as env,tt546_install as roi
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far,tt1065_rotary_transfer as body
    sys.setrecursionlimit(6000)
    os.sched_setaffinity(0,{sorted(os.sched_getaffinity(0))[slot]})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    files = {Path(__file__),ROOT/'PROTOCOL.md',plan,motor.BANK,body.MODEL}
    files.update(Path(o.__file__) for o in (w,w.G.S.C.speed,far,body,motor,motor.cam,flight,policy,
                                           policy.table,policy.servo,native,game,source))
    ready = _read(plan)['ready']
    stand = game.cap.opening.live.base.stand
    actor,arm = motor.Motor(False),body.Arm()
    p,r,states = list(reconstruct(actor,files))[slot]
    cases = []
    files.update(Path(m.__file__) for m in (env,roi,roi.ROI,env.S.C,env.S.V))
    with stand.arena_context():
        env.S.C.worker([min(os.sched_getaffinity(0))])
        a,res = env.S.M.WORLD[0]
        game.cap.opening.geometry(a.model,'stock')
        a.max_steps = 1000000
        with patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([]):
            for method,theta in zip(ROLES,states,strict=True):
                cases.append(opening(a,res,env,roi,w,arm,p,r,theta,method,ready))
    _write(ROOT/f'opening-{slot}.json.gz',dict(launch=p['card']['id'],states=states,cases=cases,
          cpu=process_time()-start,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    print(p['card']['id'],[t['side'] for t in cases],np.round(states,3),flush=True)


if __name__=='__main__':
    run(int(sys.argv[1]))
