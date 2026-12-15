"""CL106. Native recovery from prior departure to the same early strike."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import advance as trial,advance_score as base
from .advance import a,cap,T,LEAD,_read,_write,digest

ROOT = Path('artifacts/cl106_central_recovery')
PLAN = ROOT/'PROTOCOL.md'


def central(previous):
    candidates = previous['target'][~previous['original'],7:12]
    return (np.max(candidates,0)+np.min(candidates,0))/2


def command(ref,step,goal):
    return np.r_[np.clip((goal-ref[:5])/step[:5],-.8,.8),0.]


def prepare(world,m,p,k,w,goal,long):
    world.launch(p['shot'],card=p['card'])
    world.partner.reset(seed=p['card']['seed'])
    prev,now = p['windows'][k-1:k+1]
    begin,stop = prev['outgoing'][0][0],now['t']-LEAD
    assert prev['t']+len(prev['ticks'])==begin<stop
    def reference():
        return world.data.ctrl[world._arm_ids[1][2]].copy()
    initial = None
    for t,u in enumerate(np.array(p['actions'])[:stop]):
        if t>=begin:
            if initial is None:
                initial = reference()
            u = command(reference(),m.limits[0],goal)
        last = world.joints.copy()
        _,_,end,cap_end,_ = world.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not cap_end
        if end:
            return None,initial,t+1-begin
    expect = [v for v in p['events'] if v['step']<=stop]
    assert w.digest_json(world.events)==w.digest_json(expect)
    args = (np.zeros_like(m.actor.gain),world.joints,last,reference(),m.limits[0])
    return long.P.cache._Cut.capture(world,args),initial,stop-begin


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt1432_long_cut as long
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt1065_rotary_transfer as body
    os.sched_setaffinity(0,{core})
    start = process_time()
    old,_,files = base.prior.load()
    goal = central(old)
    meta = trial.ROOT/f'trial-{panel}-{slot}.json'
    files.update([PLAN,Path(__file__),body.MODEL,meta,trial.ROOT/'results.json',w.G.S.C.NEAR.source.PLAN])
    files.update(Path(o.__file__) for o in (cap,trial,a,a.early.b.stand,body,T,s.A,long,s.C,base,w,far))
    assert all(digest(k)==h for k,h in _read(meta)['pins'].items())
    with np.load(meta.with_suffix('.npz')) as f:
        data = dict(f)
    assert set(old['launch']).isdisjoint(data['launch'])
    twist = cap.angle(panel,slot)
    m = long.P.T.motor('prior')
    paths = []
    ready = _read(w.G.S.C.NEAR.source.PLAN)['ready']
    with (cap.scene(panel,slot),cap.old.fixed.base.stand.arena_context(),w.G.S.C.speed.fast_court(),
          w.W.court(ready) as (world,_),patch.object(w.N,'S',far),w.N.course(world),
          w.G.S.C.NEAR.local.partner.enabled([])):
        world.max_steps = 1000000
        cap.old.fixed.base.old.base.check(world.model,twist/.06)
        for d,n,p,window,amount in cap.records(panel,slot,files):
            key = d['index'][n,:5]
            take = np.flatnonzero((data['index']==key).all(1)&(data['role']==2))
            assert len(take)
            c,initial,steps = prepare(world,m,p,key[-1],w,goal,long)
            paths.append((key,take,c,initial,steps,bool(d['latch'][n]),window))
            print('prepared',key,steps,c is not None,flush=True)
    setup = s.L.setup
    with cap.scene(panel,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = a.early.b.stand.setup(s)
    twist = cap.angle(panel,slot)
    for model in (arena.model,sim.model):
        cap.old.fixed.base.old.base.check(model,twist/.06)
    arm = body.Arm()
    a.adapt(arm,twist)
    records = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena),patch.object(a,'extended',trial.extended):
        for key,take,c,initial,steps,latch,window in paths:
            def repeat(x):
                return np.repeat(np.asarray(x)[None],len(take),axis=0)
            if c is None:
                q = ref = np.full(5,np.nan)
                out = {name:np.full_like(data[name][take],np.nan) for name in ('pre','approach','exit','landing')}
                out['survived'] = np.zeros((len(take),9),bool)
                out['tested'] = out['survived'].copy()
            else:
                q,ref = c.args[1][:5],c.args[3][:5]
                tick = dict(ref=np.array(window['ticks'][0]['ref']))
                rate,u = trial.motions(tick,dict(ref=ref),m.limits,data['target'][take],arm,np.zeros((LEAD,5)))
                np.testing.assert_array_equal(rate,data['rate'][take])
                tapes = u[len(take):]
                assert abs(tapes).max()<=.8
                out = a.measure(s,arena,sim,c,latch,tapes)
            records.append(dict(index=data['index'][take],q=repeat(q),ref=repeat(ref),initial=repeat(initial),
                           steps=repeat(steps),ready=repeat(c is not None),goal=repeat(goal),**out))
            print(key,len(take),round(process_time()-start,2),flush=True)
    dest = ROOT/f'trial-{panel}-{slot}.npz'
    np.savez_compressed(dest,**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt1432_long_cut,tt1188_switch_witness,tt2260_low_after_high
    if len(sys.argv)>1:
        run(0,0,min(os.sched_getaffinity(0)))
    else:
        cap.batch(run,ROOT,'trial')
