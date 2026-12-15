"""CL104. Give the same sampled strike an extra 12 controls to get ready."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
import numpy as np
from . import reach_audit as cap,switched_access as a
from .reach_audit import LEAD,_read,_write,digest

ROOT = Path('artifacts/cl104_advance')
PLAN = ROOT/'PROTOCOL.md'
T = a.T


def extended(arena,sim,c,latch,u):
    from scripts.experimental import tt1432_long_cut as long
    assert u.shape[1:]==(32+LEAD,5)
    u = np.pad(u,((0,0),(0,a.LENGTH-u.shape[1]),(0,0)))
    c.restore(arena)
    tr = np.full((len(u),120,17),np.nan)
    native = sim.trajectories
    def record(*args,**kwargs):
        return native(*args,traces=tr,**kwargs)
    fn = a.instrumented(latch)
    with patch.object(sim,'trajectories',record),patch.multiple(long.C,N=a.LENGTH,compiled=lambda:fn):
        out = long.P.E.measure(sim,c.args,u)
    return out,tr[:,0,:15].copy()


def travel(rows,q,seconds,speed):
    return np.max(abs(rows[:,7:12]-q),axis=1)<=speed*(rows[:,0]+seconds)


def options(g,arm,bank,tree,limits,arena,guard,path,q,prior,anchor):
    l = g.L
    try:
        hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],limits)
    except ValueError as exc:
        if 'need at least one array to concatenate' not in str(exc):
            raise
        hits = np.zeros((0,19))
    hits = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    # Neutralize the original travel filter to retain every estimated
    # return-capable face before applying each of the two time budgets.
    viable = a.early.practice.old.candidates(hits,hits[:,7:12],limits,arm,l)
    normal = travel(viable,q,0.,l.S.SPEED)
    earlier = travel(viable,prior,LEAD/60,l.S.SPEED)
    pool = viable[normal|earlier]
    def valid(r):
        return T.u.static(arena,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
    labels = a.early.window(60*(pool[:,0]-anchor))
    groups = [a.early.choose(pool[labels==k],limits[1],valid) for k in range(3)]
    counts = [len(hits),len(viable),normal.sum(),earlier.sum(),(earlier&~normal).sum(),*map(len,groups)]
    return np.vstack(groups),counts


def motions(tick,prior,limits,opts,arm,prefix):
    rate,later = a.commands(tick,limits,arm,opts)
    u = np.concatenate((np.broadcast_to(prefix,(len(opts),LEAD,5)),later),axis=1)
    stride,lo,hi = limits[:,:5]
    ref = np.broadcast_to(prior['ref'][:5],rate.shape).copy()
    earlier = np.empty_like(u)
    for t in range(LEAD+32):
        phase = np.clip(t+3.-LEAD-60*opts[:,0:1],-6.,3.)
        goal = np.clip(opts[:,7:12]+phase*rate,lo,hi)
        cmd = np.clip((goal-ref)/stride,-.8,.8)
        ref += stride*cmd
        earlier[:,t] = cmd
    return rate,np.vstack((u,earlier))


def run(panel,slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt2362_face_access as g,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as player,tt1730_approach_history as opt
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    setup = s.L.setup
    with cap.scene(panel,slot),patch.object(s.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = a.early.b.stand.setup(s)
    twist = cap.angle(panel,slot)
    for model in (arena.model,sim.model):
        a.cap.fixed.base.old.base.check(model,twist/.06)
    assert arena.model.geom('cl026_support').id in sim.second
    guard = ArmClearance(arena.model)
    l = g.L
    flight = l.B.H.native.NativeBallFlight(arena)
    arm = l.S.body.Arm()
    a.adapt(arm,twist)
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    files = {PLAN,Path(__file__),l.S.body.MODEL,player.BANK}
    files.update(Path(o.__file__) for o in (cap,cap.old,a,a.early,a.early.practice.old,T,T.u,s.D,s.A,s.C,
                 g,l,l.S,l.S.body,l.B.H.native,long,player,opt,cap.old.fixed.base,a.early.b.stand))
    with np.load(player.BANK) as f:
        motor = dict(f)
    records = []
    with s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena),patch.object(a,'extended',extended):
        for d,n,p,w,amount in cap.records(panel,slot,files):
            np.testing.assert_array_equal(d['limits'],m.limits)
            key = d['index'][n,:5]
            k = key[4]
            delivery = p['placements']['delivered'][k]
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            prior = w['pre'][-LEAD]
            c = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),long.D.args(w,m,-LEAD))
            latch = bool(d['latch'][n])
            u = cap.old.fixed.base.motion(player,tick,m.limits,motor,amount)
            prefix = np.array(p['actions'][w['t']-LEAD:w['t']])[:,:5]
            tape = np.vstack([prefix,u])
            actual = np.array(p['actions'][w['t']-LEAD:w['t']+len(w['ticks'])])
            assert np.max(abs(actual[:,5]))<1.e-12 and len(actual)<=a.LENGTH
            np.testing.assert_allclose(actual[:,:5],np.pad(tape,((0,a.LENGTH-len(tape)),(0,0)))[:len(actual)],atol=1.e-10)
            raw = a.measure(s,arena,sim,c,latch,tape[None])
            assert raw['survived'][0,4]==p['credit'][k]['legal']
            anchor = raw['approach'][0,0]-LEAD/60
            assert np.isfinite(anchor) and bool(raw['approach'][0,18])==bool(delivery.get('near_contact'))
            if delivery.get('near_contact') and np.isfinite(raw['exit'][0,2:5]).all():
                sep = next((e for e in p['events'] if e['time']>=delivery['near_contact']['time']
                            and e.get('collider')=='learner_racket'),None)
                if sep:
                    np.testing.assert_allclose(raw['exit'][0,2:5],sep['velocity'],atol=1.e-7,rtol=0.)
            q,q0 = tick['q'][:5],np.array(prior['q'][:5])
            path = g.path(flight,dict(leg=k),p,w)
            c.restore(arena)
            opts,stages = options(g,arm,bank,tree,m.limits,arena,guard,path,q,q0,anchor)
            rates = np.empty((0,5))
            if len(opts):
                rates,tapes = motions(tick,prior,m.limits,opts,arm,prefix)
                assert abs(tapes).max()<=.8+1.e-12
                alt = a.measure(s,arena,sim,c,latch,tapes)
                raw = {name:np.concatenate([v,alt[name]]) for name,v in raw.items()}
            size = 1+2*len(opts)
            def repeat(x):
                return np.repeat(np.asarray(x)[None],size,axis=0)
            records.append(dict(index=repeat(key),role=np.r_[0,np.repeat([1,2],len(opts))],counts=repeat(stages),
                 q=repeat(q),q0=repeat(q0),amount=repeat(amount),forecast=repeat(opt.flight(tick['x'])),
                 launch=repeat(p['card']['id']),depth=repeat(-delivery['near_bounce']['ball'][1]),
                 fixture=repeat(k+1==len(p['windows']) and p['terminal']['reason']=='fixture_contact'),
                 target=np.vstack([np.full((1,21),np.nan),opts,opts]),rate=np.vstack([np.zeros(5),rates,rates]),**raw))
            print(key,stages[:4],size,round(process_time()-start,2),flush=True)
    dest = ROOT/f'trial-{panel}-{slot}.npz'
    np.savez_compressed(dest,**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice,tt2362_face_access,tt1432_long_cut,tt2054_live_policy
    cap.batch(run,ROOT,'trial')
