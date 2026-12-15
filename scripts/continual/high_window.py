"""CL125. Vary recovery duration with an identical set of candidate strikes."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import high_capture as cap,advance as old,face_map as high
from .high_capture import ROOT,LEAD,PLAN,b,_read,_write,digest
from .advance import T,a

BUDGETS = (0,12,LEAD)


def targets(g,arm,bank,tree,limits,arena,guard,path,states,anchor):
    l = g.L
    hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),states[0]][None],limits)
    hits = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    viable = a.early.practice.old.candidates(hits,hits[:,7:12],limits,arm,l)
    masks = np.stack([old.travel(viable,q,t/60,l.S.SPEED) for q,t in zip(states,BUDGETS,strict=True)])
    pool = viable[masks.any(0)]
    def valid(r):
        return T.u.static(arena,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
    labels = a.early.window(60*(pool[:,0]-anchor))
    groups = [a.early.choose(pool[labels==k],limits[1],valid) for k in range(3)]
    counts = [len(hits),len(viable),*masks.sum(1),*map(len,groups)]
    return np.vstack(groups),counts


def movement(ref,limits,prefix,opts,rates,lead):
    stride,lo,hi = limits[:,:5]
    current = np.broadcast_to(ref[:5],rates.shape).copy()
    tape = np.empty((len(opts),LEAD+32,5))
    for j in range(len(tape[0])):
        if j<LEAD-lead:
            cmd = prefix[j]
        else:
            phase = np.clip(j+3.-LEAD-60*opts[:,0:1],-6.,3.)
            goal = np.clip(opts[:,7:12]+phase*rates,lo,hi)
            cmd = np.clip((goal-current)/stride,-.8,.8)
        current = np.clip(current+stride*cmd,lo,hi)
        tape[:,j] = cmd
    return tape


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as s,tt2362_face_access as g,tt1432_long_cut as long
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    setup = s.L.setup
    with patch.object(s.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = b.stand.setup(s)
    guard = ArmClearance(arena.model)
    l = g.L
    flight = l.B.H.native.NativeBallFlight(arena)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += b.stand.DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    src = ROOT/f'cuts-{slot}.json'
    assert all(digest(k)==v for k,v in _read(src)['pins'].items())
    files = {PLAN,Path(__file__),l.S.body.MODEL,src,high.DATA}
    files.update(Path(o.__file__) for o in (cap,old,high,a,a.early,a.early.practice.old,T,T.u,s.D,s.A,s.C,
                 g,l,l.S,l.S.body,l.B.H.native,long,b,b.stand))
    with np.load(src.with_suffix('.npz')) as f,np.load(b.DATA) as h,np.load(high.DATA) as v:
        d,orig,motor = dict(f),dict(h),dict(v)
    records = []
    with (s.L.P.S.C.NEAR.local.partner.enabled([]),s.L.P.T.course(arena),
          patch.object(a,'extended',old.extended),patch.object(old,'LEAD',LEAD)):
        for i,k,p in cap.points(files):
            if i not in d['i']:
                continue
            n, = np.flatnonzero(d['i']==i)
            window = p['windows'][k]
            ref = d['ref'][n]
            args = (np.zeros_like(m.actor.gain),d['q'][n],d['prev'][n],ref,m.limits[0])
            c = long.P.cache._Cut(d['state'][n],bool(d['received'][n]),args)
            tick = window['ticks'][0]
            prefix = np.array(p['actions'][window['t']-LEAD:window['t']])[:,:5]
            controls = np.vstack((orig['u'][i:i+1],high.motion(tick['ref'],m.limits,motor['values'][i,1:2])))
            tapes = np.concatenate((np.tile(prefix,(2,1,1)),controls),axis=1)
            states = np.array([tick['q'][:5],window['pre'][-12]['q'][:5],d['q'][n,:5]])
            path = g.path(flight,dict(leg=k),p,window)
            c.restore(arena)
            opts,counts = targets(g,arm,bank,tree,m.limits,arena,guard,path,states,orig['approach'][i,0,0])
            rates = np.empty((0,5))
            if len(opts):
                rates,standard = a.commands(tick,m.limits,arm,opts)
                moves = [movement(ref,m.limits,prefix,opts,rates,t) for t in BUDGETS]
                np.testing.assert_allclose(moves[0][:,LEAD:],standard,atol=1.e-9,rtol=0.)
                tapes = np.concatenate([tapes,*moves])
            assert abs(tapes).max()<=.8+1.e-10
            obs = a.measure(s,arena,sim,c,bool(d['latch'][n]),tapes)
            np.testing.assert_array_equal(obs['survived'][:2,4],motor['win'][i,[0,2]])
            np.testing.assert_array_equal(obs['approach'][:2,18],motor['approach'][i,[0,2],18])
            size = len(tapes)
            records.append(dict(index=np.full(size,i),role=np.r_[0,1,np.repeat([2,3,4],len(opts))],
                        counts=np.tile(counts,(size,1)),states=np.tile(states,(size,1,1)),
                        target=np.vstack([np.full((2,21),np.nan)]+[opts]*3),
                        rate=np.vstack([np.zeros((2,5))]+[rates]*3),**obs))
            print(i,counts,int(obs['survived'][:,4].sum()),flush=True)
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.concatenate([r[k] for r in records]) for k in records[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    cap.batch(run,'trial')
