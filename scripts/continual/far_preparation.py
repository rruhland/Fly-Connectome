"""CL199. Change preparation on the same native delivery, with a fixed optical stream."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import numpy as np
from . import far_cue as guard,high_capture as capture,pan_games as prior
from .pan_games import arc,pan,stroke
from .drive_trials import advance,windup,stand,digest,_read,_write
from .shoulder_recovery import drive

ROOT = Path('artifacts/cl199_far_preparation')
ROLES = ('original','late','early','scrambled')


def cases(files):
    meta = guard.ROOT/'results.json'
    files.add(meta)
    d = _read(meta)
    assert d['passed'] and all(digest(k)==v for k,v in d['pins'].items())
    for roster,group in enumerate(d['results'][:2]):
        selected = [r for r in group['cases'] if r['early']]
        assert len(selected)==20
        for j,r in enumerate(selected):
            files.add(Path(r['path']))
            yield roster,r,selected[(j+7)%len(selected)]['early'][1]


def aim(f,limits):
    q,v = (arc.target(f) if abs(f[0])<.16 else pan.target(f,'pan',limits))[:2]
    return np.clip(q-6*v,*limits[1:,:5])


def prepare(ref,limits,recorded,lead,first,normal,other):
    step,lo,hi = limits[:,:5]
    plans = np.repeat(recorded[None],4,axis=0)
    state = np.tile(ref[:5],(4,1))
    early = np.stack([aim(f,limits) for f in (first,other)])
    goal = aim(normal,limits)
    for j in range(len(recorded)):
        if j<lead:
            plans[2:,j] = np.clip((early-state[2:])/step,-.8,.8)
        else:
            plans[1:,j] = np.clip((goal-state[1:])/step,-.8,.8)
        state = np.clip(state+step*plans[:,j],lo,hi)
    return plans,goal


def swing(f,update,ref,limits):
    def movement(z,reference):
        if abs(f[0])>=.16:
            return stroke.motion(pan,z,limits,'pan',reference)[0]
        return arc.follow(z,reference,limits,True)[0]
    u = movement(f,ref)
    if update is not None:
        now = ref.copy()
        for cmd in u[:6]:
            now = np.clip(now+limits[0,:5]*cmd,*limits[1:,:5])
        u[6:] = movement(update,now)[:26]
    return u


def prefix(a,m,p,stop,w,long):
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    for cmd in np.asarray(p['actions'])[:stop]:
        last = a.joints.copy()
        _,_,done,cap,_ = a.exchange(cmd,w.W.motor.MP.FAR_COMMAND)
        assert not (done or cap)
    assert w.digest_json(a.events)==w.digest_json([e for e in p['events'] if e['step']<=stop])
    ref = a.data.ctrl[a._arm_ids[1][2]].copy()
    args = (np.zeros_like(m.actor.gain),a.joints.copy(),last,ref,m.limits[0])
    return long.P.cache._Cut.capture(a,args),long.P.V.table_contact(p['events'],stop)


def evaluate(t,a,m,sim,opt,F,bank,case):
    index,roster,r,other,p,cut,latch = case
    w = p['windows'][r['k']]
    start,forecast = r['early']
    length = w['t']-start
    assert 0<r['lead']<=length and length+32<=advance.a.LENGTH
    x = next(x for j,x,*_ in p['windows'][r['k']-1]['anticipation'] if j==r['normal'])
    normal = opt.flight(x)
    src = np.asarray(p['actions'][start:w['t']])
    assert abs(src[:,5]).max()<1e-10
    prep,goal = prepare(cut.args[3],m.limits,src[:,:5],r['lead'],forecast,normal,other)
    u = np.pad(prep,((0,0),(0,32),(0,0)))
    tick = {k:np.asarray(v) for k,v in w['ticks'][0].items()}
    f = opt.flight(tick['x'])
    np.testing.assert_array_equal(f,r['late'])
    x6 = w['ticks'][6]['x']
    update = opt.flight(x6) if x6 is not None and x6[4]<-.85 else None
    with patch.object(advance,'LEAD',length),patch.object(windup,'LEAD',length):
        state = windup.measure(a,sim,cut,latch,u)[1]
        np.testing.assert_allclose(state[0],np.r_[tick['q'][:5],tick['ref'][:5]],atol=1.e-9,rtol=0.)
        original = (arc.issue(F,opt,bank,w,f,tick['q'][:5],tick['ref'][:5],m.limits)[0][-1]
                    if arc.active(f) else F.gesture(tick,m.limits,bank,1))
        n = min(32,len(w['ticks']))
        np.testing.assert_allclose(original[:n],np.array(p['actions'][w['t']:w['t']+n])[:,:5],atol=1.e-10,rtol=0.)
        u[0,length:] = original
        for j in (1,2,3):
            u[j,length:] = swing(f,update,state[j,5:],m.limits)
        assert abs(u).max()<=.800000001
        result = []
        for dz in (0.,-.001,.001):
            c = t.A.shifted(a,cut,dz) if dz else cut
            obs = advance.extended(a,sim,c,latch,u)[0]
            if not dz:
                approach = obs['approach']
            result.append(obs['legal'])
        win = np.stack(result,axis=1).astype(bool)
        assert win[0,0]==r['paid'],(index,win,r)
    print(index,length,win[:,0].astype(int),flush=True)
    return dict(index=index,roster=roster,length=length,ref=cut.args[3],normal=normal,goal=goal,
           state=state,u=np.pad(u,((0,0),(0,advance.a.LENGTH-u.shape[1]),(0,0))),approach=approach,win=win)


def run(slot,core):
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    os.sched_setaffinity(0,{core})
    start = process_time()
    plan = w.G.S.C.NEAR.source.PLAN
    files = {plan,Path(__file__),ROOT/'PROTOCOL.md',F.BANK}
    files.update(Path(o.__file__) for o in (guard,capture,capture.b,capture.b.cap.live,prior,arc,pan,stroke,
                    advance,windup,stand,drive,w,far,t.A,long,F,opt))
    pending = []
    with (capture.b.cap.live.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(_read(plan)['ready']) as (a,_),
          patch.object(w.N,'S',far),w.N.course(a),w.G.S.C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        m = long.P.T.motor('prior')
        for index,(roster,r,other) in enumerate(cases(files)):
            if index%4!=slot:
                continue
            p = _read(Path(r['path']))['points'][r['point']]
            assert r['early'][0]>r['opponent']
            pending.append((index,roster,r,other,p,*prefix(a,m,p,r['early'][0],w,long)))
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),np.load(F.BANK) as f:
        bank = dict(f)
        rows = [evaluate(t,a,m,sim,opt,F,bank,row) for row in pending]
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,limits=m.limits,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    with patch.object(capture,'ROOT',ROOT):
        capture.batch(run,'trial')
