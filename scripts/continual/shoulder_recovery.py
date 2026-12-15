"""CL187. Change only shoulder preparation. Keep opponent and prerecorded targets."""
import os
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import ranked_faces as rank,early_faces as earlier
from .ranked_faces import trial,stand,advance,drive,window,LEAD,digest,_read,_write

ROOT = Path('artifacts/cl187_shoulder_recovery')
GOAL = -.30
HARD = earlier.INDEX[:-1]


def recover(reference,step):
    return np.clip((GOAL-reference)/step,-.8,.8)


def command(source,ref,initial,limits,lead):
    # After the cue restore the original absolute path with normal slew limits.
    step,lo,hi = limits[:,:5]
    original,now = ref[:5].copy(),initial[:5].copy()
    tape = []
    for j,u in enumerate(source):
        original = np.clip(original+step*u,lo,hi)
        v = np.clip((original-now)/step,-.8,.8)
        if j<LEAD-lead:
            v[1] = recover(now[1],step[1])
        now = np.clip(now+step*v,lo,hi)
        tape.append(v)
    return np.array(tape)


def prepare(a,m,p,k,w,long):
    stop = p['windows'][k]['t']-LEAD
    start = p['credit'][k-1]['t']+1
    assert start<stop and p['credit'][k-1]['legal']
    a.launch(p['shot'],card=p['card'])
    a.partner.reset(seed=p['card']['seed'])
    def reference():
        return a.data.ctrl[a._arm_ids[1][2]].copy()
    for t,u in enumerate(np.array(p['actions'])[:stop]):
        if t>=start:
            u[1] = recover(reference()[1],m.limits[0,1])
        last = a.joints.copy()
        _,_,done,cap,_ = a.exchange(u,w.W.motor.MP.FAR_COMMAND)
        assert not cap
        if done:
            return None,t+1-start
    assert w.digest_json(a.events)==w.digest_json([e for e in p['events'] if e['step']<=stop])
    args = (np.zeros_like(m.actor.gain),a.joints.copy(),last,reference(),m.limits[0])
    return long.P.cache._Cut.capture(a,args),stop-start


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt1188_switch_witness as w,tt2260_low_after_high as far
    os.sched_setaffinity(0,{core})
    start = process_time()
    d,b,_,_,files = trial.archives()
    cuts = trial.cuts(d,files)
    src = rank.ROOT/'responses.npz'
    audit = rank.ROOT/'checks.json'
    assert all(digest(k)==v for k,v in _read(audit)['pins'].items())
    with np.load(src) as f:
        catalog = dict(f)
    plan = w.G.S.C.NEAR.source.PLAN
    files.update([plan,src,audit,ROOT/'PROTOCOL.md',Path(__file__)])
    files.update(Path(o.__file__) for o in (rank,earlier,t.A,trial,trial.cap,trial.cap.cap,stand,advance,drive,window,w,far,long))
    todo = []
    ready = _read(plan)['ready']
    with (trial.cap.cap.b.cap.live.arena_context(),w.G.S.C.speed.fast_court(),w.W.court(ready) as (world,_),
          patch.object(w.N,'S',far),w.N.course(world),w.G.S.C.NEAR.local.partner.enabled([])):
        world.max_steps = 1000000
        m = long.P.T.motor('prior')
        for i,(idx,k,p) in enumerate(trial.cap.points(files)):
            if i%4!=slot:
                continue
            assert b['index'][i]==idx and b['launch'][i]==p['card']['id']
            depth = -p['placements']['delivered'][k]['near_bounce']['ball'][1]
            if i not in HARD and not (depth>=1.1 and d['outcome'][i,0].all()):
                continue
            assert b['start_pad'][i]==0
            cut,n = prepare(world,m,p,k,w,long)
            todo.append((i,depth,cut,n))
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',LEAD),
          patch.object(window,'LEAD',LEAD),patch.object(drive,'extended',advance.extended)):
        for i,depth,changed,n in todo:
            s = cuts[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            latch = bool(s['latch'])
            lead = int(b['lead'][i])
            stock_tape = b['u'][i,0]
            ids = np.flatnonzero((catalog['index']==i)&(catalog['role']==2))
            assert bool(len(ids))==(i in HARD)
            baseline = catalog['u'][ids] if len(ids) else stock_tape[None]
            old = drive.measure(t,a,sim,c,latch,baseline)
            if len(ids):
                np.testing.assert_array_equal(old['approach'],catalog['approach'][ids])
                np.testing.assert_array_equal(old['survived'],catalog['survived'][ids])
            else:
                np.testing.assert_array_equal(old['approach'][0],b['approach'][i,0])
                np.testing.assert_array_equal(old['survived'][0,[4,0,8]],d['outcome'][i,0])
            if changed is None:
                q = ref = np.full(6,np.nan)
                tape = np.full_like(baseline,np.nan)
                alt = {k:np.zeros_like(v) if v.dtype==bool else np.full_like(v,np.nan) for k,v in old.items()}
            else:
                q,ref = changed.args[1],changed.args[3]
                def ball(cut):
                    cut.restore(a)
                    return np.r_[a.ball,a.velocity,a.spin]
                np.testing.assert_allclose(ball(changed),ball(c),rtol=0,atol=1.e-9)
                assert c.received==changed.received
                prefix = command(stock_tape,s['ref'],ref,m.limits,lead)
                if len(ids):
                    assert not catalog['late'][ids].any() or np.all(catalog['late'][ids]<=1)
                    tape = np.concatenate([window.movement(ref,m.limits,prefix,catalog['target'][j:j+1],
                             catalog['rate'][j:j+1],0 if catalog['late'][j] else lead) for j in ids])
                else:
                    tape = prefix[None]
                assert np.max(abs(tape))<=.80000001
                alt = drive.measure(t,a,sim,changed,latch,tape)
            def tile(v):
                return np.broadcast_to(v,(len(tape),*np.shape(v)))
            rows.append(dict(index=tile(i),depth=tile(depth),steps=tile(n),lead=tile(lead),interrupted=tile(changed is None),
                         original_q=tile(s['q']),original_ref=tile(s['ref']),q=tile(q),ref=tile(ref),u=tape,
                         **{k:np.stack([v,alt[k]],axis=1) for k,v in old.items()}))
            print(i,len(tape),n,int(alt['survived'][:,4].sum()),flush=True)
    path = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(path,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    with patch.object(trial.cap.cap,'ROOT',ROOT):
        trial.cap.cap.batch(run,'trial')
