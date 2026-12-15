"""CL089. Privileged practice on the actual post-switch returns, outside deployment."""
from functools import lru_cache
from unittest.mock import patch
import os
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import switched_capture as cap,earned_access as early
from .switched_capture import ROOT,PLAN,_read,_write,digest

SHIFTS = np.arange(-4,5)*.00025
T = early.practice.t


def adapt(arm,twist):
    # Extra neck length along the final distal axis. Roll rotates the normal
    # but the centre remains on the same handle.
    arm.coef[:3,0] += early.b.stand.DELTA
    arm.coef[9,0] += .006
    theta = np.arctan2(*arm.coef[-2:,1][::-1])+twist
    arm.coef[-2:,1] = np.cos(theta),np.sin(theta)


def records(panel,slot,m,long,files):
    path = ROOT/f'cuts-{panel}-{slot}.npz'
    meta = path.with_suffix('.json')
    assert all(digest(f)==h for f,h in _read(meta)['pins'].items())
    files.update([meta,path])
    with np.load(path) as f:
        d = dict(f)
    np.testing.assert_array_equal(d['limits'],m.limits)
    for n,(a,b,i,j,k) in enumerate(d['index']):
        assert (a,b)==(panel,slot) and k>0
        g = _read(cap.source(a,b,i))
        p = g['points'][j]
        window = p['windows'][k]
        start = sum(len(pt['windows']) for pt in g['points'][:j])
        amount = g['impulse']['choices'][start+k]
        cut = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(window,m,0))
        yield d['index'][n],p,window,cut,bool(d['latch'][n]),amount


def options(g,arm,bank,tree,m,a,guard,path,q,anchor):
    l = g.L
    try:
        hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],m.limits)
    except ValueError as exc:
        if 'need at least one array to concatenate' not in str(exc):
            raise
        hits = np.zeros((0,19))
    eligible = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    candidates = early.practice.old.candidates(eligible,q,m.limits,arm,l)
    def valid(r):
        return T.u.static(a,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
    labels = early.window(60*(candidates[:,0]-anchor))
    return np.vstack([early.choose(candidates[labels==k],m.limits[1],valid) for k in range(3)])


def commands(tick,limits,arm,opts):
    rates = np.stack([T.drive(arm,o) for o in opts])
    u = np.vstack([T.motion(tick['ref'],limits,o[7:12],o[0]*60,v,np.zeros((1,5)))
                   for o,v in zip(opts,rates,strict=True)])
    return rates,u


LENGTH = 72


@lru_cache(maxsize=2)
def instrumented(latch):
    # TT2160 instruments the pre-contact velocity via a compilation hook.
    # Keep TT1432's explicit command tape through the longest observed hold.
    from scripts.experimental import tt1432_long_cut as long,tt2160_deep_contact as view
    def compile_long(_):
        return long.compiled.__wrapped__(latch)
    with patch.object(long,'LENGTH',LENGTH),patch.object(view,'COMPILE',compile_long):
        return view.instrument.__wrapped__(True)


def extended(a,sim,c,latch,u):
    from scripts.experimental import tt1432_long_cut as long
    assert u.shape[1:]==(32,5)
    u = np.pad(u,((0,0),(0,LENGTH-32),(0,0)))
    c.restore(a)
    tr = np.full((len(u),120,17),np.nan)
    native = sim.trajectories
    def record(*args,**kwargs):
        return native(*args,traces=tr,**kwargs)
    fn = instrumented(latch)
    with patch.object(sim,'trajectories',record),patch.multiple(long.C,N=LENGTH,compiled=lambda:fn):
        out = long.P.E.measure(sim,c.args,u)
    return out,tr[:,0,:15].copy()


def measure(s,a,sim,c,latch,u):
    out,pre = extended(a,sim,c,latch,u)
    win = out['legal'].astype(bool)
    survived = np.zeros((len(u),len(SHIFTS)),bool)
    tested = survived.copy()
    for h in (4,0,8,1,2,3,5,6,7):
        take = np.ones(len(u),bool) if h==4 else win if h in (0,8) else survived[:,[0,8]].all(1)
        if take.any():
            if h==4:
                result = win
            else:
                alt = s.A.shifted(a,c,SHIFTS[h])
                result = extended(a,sim,alt,latch,u[take])[0]['legal']
            survived[take,h] = result
            tested[take,h] = True
    return dict(survived=survived,tested=tested,pre=pre,approach=out['approach'],exit=out['exit'],landing=out['landing'])


def run(panel,slot):
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as s,tt2362_face_access as g,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as player,tt1730_approach_history as opt
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    affinity = os.sched_getaffinity(0)
    with cap.scene(panel,slot):
        a,m,sim,stock = early.b.stand.setup(s)
    os.sched_setaffinity(0,affinity)
    twist = cap.PANEL[panel].ANGLES[slot]
    for model in (a.model,sim.model):
        cap.fixed.base.old.base.check(model,twist/.06)
    guard = ArmClearance(a.model)
    l = g.L
    flight = l.B.H.native.NativeBallFlight(a)
    arm = l.S.body.Arm()
    adapt(arm,twist)
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    files = {PLAN,Path(__file__),l.S.body.MODEL,player.BANK}
    files.update(Path(o.__file__) for o in (cap,early,early.practice.old,T,T.u,s.D,s.A,s.C,g,l,l.S,l.S.body,
                 l.B.H.native,long,player,opt,cap.fixed.base,early.b.stand))
    with np.load(player.BANK) as f:
        motor = dict(f)
    rows = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(a):
        for key,p,w,c,latch,amount in records(panel,slot,m,long,files):
            k = key[-1]
            delivery = p['placements']['delivered'][k]
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            u = cap.fixed.base.motion(player,tick,m.limits,motor,amount)
            n = min(len(u),len(w['ticks']))
            np.testing.assert_allclose(u[:n],np.array(p['actions'][w['t']:w['t']+n])[:,:5],atol=1.e-10,rtol=0.)
            obs = measure(s,a,sim,c,latch,u[None])
            assert obs['survived'][0,4]==p['credit'][k]['legal'],(key,obs['exit'],obs['approach'])
            assert len(w['ticks'])<=LENGTH
            assert not np.asarray(p['actions'][w['t']+32:w['t']+len(w['ticks'])]).any()
            anchor = obs['approach'][0,0]
            assert np.isfinite(anchor) and bool(obs['approach'][0,18])==bool(delivery.get('near_contact'))
            q = tick['q'][:5]
            c.restore(a)
            pose = arm.pose(q)[0]
            error = T.u.static(a,guard,q,pose[:3],pose[3:])
            path = g.path(flight,dict(leg=k),p,w)
            opts = options(g,arm,bank,tree,m,a,guard,path,q,anchor)
            rates = np.zeros((0,5))
            if len(opts):
                rates,tapes = commands(tick,m.limits,arm,opts)
                alternatives = measure(s,a,sim,c,latch,tapes)
                obs = {z:np.concatenate((v,alternatives[z])) for z,v in obs.items()}
            size = 1+len(opts)
            def repeat(x):
                return np.repeat(np.asarray(x)[None],size,axis=0)
            rows.append(dict(index=repeat(key),original=np.arange(size)==0,q=repeat(q),amount=repeat(amount),
                       forecast=repeat(opt.flight(tick['x'])),launch=repeat(p['card']['id']),geometry=repeat(error),
                       depth=repeat(-delivery['near_bounce']['ball'][1]),fixture=repeat(
                       k+1==len(p['windows']) and p['terminal']['reason']=='fixture_contact'),
                       target=np.vstack((np.full((1,21),np.nan),opts)),rate=np.vstack((np.zeros(5),rates)),**obs))
            print(key,size,np.round(error,5),round(process_time()-start,2),flush=True)
    dest = ROOT/f'access-{panel}-{slot}.npz'
    np.savez_compressed(dest,**{z:np.concatenate([r[z] for r in rows]) for z in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()


if __name__=='__main__':
    run(*map(int,sys.argv[1:]))
