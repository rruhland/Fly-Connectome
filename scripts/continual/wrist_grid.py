"""CL144. Local wrist choices on a common set of native onset states."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import exit_signal as optical, wide_opening as base, high_capture as batch
from .exit_signal import _read,_write,digest

ROOT = Path('artifacts/cl144_wrist_grid')
PLAN = ROOT/'PROTOCOL.md'
ACTIONS = np.array([(r,f) for f in (0,-1,1) for r in (0,-1,1,-2,2)])
STEP = np.array([.06,.03])


def records(slot,m,long,files):
    for group,cap in enumerate((optical.old,optical.new)):
        path = cap.ROOT/f'cuts-{slot}.npz'
        meta = path.with_suffix('.json')
        assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
        files.update([path,meta])
        with np.load(path) as src:
            d = dict(src)
        np.testing.assert_array_equal(d['limits'],m.limits)
        for n,(panel,a,i,j,k) in enumerate(d['index']):
            assert a==slot
            if group and panel>=2:
                continue
            src = cap.source(panel,slot,i)
            files.add(src)
            game = _read(src)
            p = game['points'][j]
            w = p['windows'][k]
            cut = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(w,m,0))
            first = not k and not any(q['offers'] for q in game['points'][:j])
            yield np.r_[group,d['index'][n]],p,w,cut,bool(d['latch'][n]),first


def motion(F,bank,tick,limits):
    q,eta = F.Q.K.predict(tick['x'],bank)
    v = F.W.M.key(tick,bank['center'])
    model = {name:bank['motor_'+name] for name in ('base','x','coef')}
    z = F.Q.L.infer(v,model)[0]
    offsets = (ACTIONS*STEP)@np.eye(5)[[4,3]]
    u = np.vstack([F.Q.T.motion(tick['ref'],limits,q+delta,eta,z) for delta in offsets])
    np.testing.assert_array_equal(u[0],F.gesture(tick,limits,bank,1))
    assert u.shape==(15,32,5) and abs(u).max()<=.8
    return u


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2160_deep_contact as view
    from scripts.experimental import tt2054_live_policy as F,tt1730_approach_history as opt
    start = process_time()
    stand = base.roll_scale.b.stand
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    for model in (a.model,sim.model):
        base.cap.opening.geometry(model,'stock')
    files = {PLAN,Path(__file__),F.BANK,base.DATA,base.DATA.with_suffix('.json')}
    files.update(Path(o.__file__) for o in (base,optical,optical.new,optical.old,stand,base.replay,long,
                                           view,t.A,opt,F,F.Q.K,F.W.M,F.Q.T,F.Q.L))
    with np.load(F.BANK) as f,np.load(base.DATA) as z:
        bank,prior = dict(f),dict(z)
    lookup = {tuple(k):i for i,k in enumerate(prior['index'])}
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for key,p,w,c,latch,first in records(slot,m,long,files):
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            forecast = opt.flight(tick['x'])
            wide = int(np.flatnonzero((ACTIONS==[base.correction(forecast[0]),0]).all(1))[0])
            u = motion(F,bank,tick,m.limits)
            n = min(32,len(w['ticks']))
            np.testing.assert_allclose(u[0,:n],np.array(p['actions'][w['t']:w['t']+n])[:,:5],atol=1.e-10,rtol=0.)
            outcome = []
            for dz in (0.,-.001,.001):
                cut = t.A.shifted(a,c,dz) if dz else c
                out,pre = base.replay.extended(a,sim,cut,latch,u)
                if not dz:
                    full = dict(approach=out['approach'],landing=out['landing'],exit=out['exit'],pre=pre)
                outcome.append(out['legal'].astype(bool))
            k = key[-1]
            delivery = p['placements']['delivered'][k]
            assert bool(outcome[0][0])==p['credit'][k]['legal'],key
            assert bool(full['approach'][0,18])==bool(delivery.get('near_contact')),key
            if key[0]==0:
                i = lookup[tuple(key[1:])]
                np.testing.assert_allclose(u[[0,wide]],prior['u'][i,:2],rtol=0.,atol=1.e-12)
                np.testing.assert_array_equal(np.array(outcome)[:,[0,wide]],prior['outcome'][i,:,:2])
            rows.append(dict(index=key,launch=p['card']['id'],onset=tick['x'],forecast=forecast,first=first,
                             u=u,wide=wide,outcome=outcome,**full))
            if not len(rows)%10:
                print(slot,len(rows),round(process_time()-start,1),flush=True)
    path = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    with patch.object(batch,'ROOT',ROOT):
        batch.batch(run,'trial')
