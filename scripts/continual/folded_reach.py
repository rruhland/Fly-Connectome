"""CL188. Audit the folded workspace at several stages of the practice teacher."""
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from . import ranked_faces as base
from .ranked_faces import trial,stand,advance,simple,LEAD,digest,_read,_write

ROOT = Path('artifacts/cl188_folded_reach')
CONTACT = .097
BATCH = trial.cap.cap


def folded(q,xyz,origin):
    xy = xyz[:,:2]-origin[:2]
    return (q[:,1]<=0.)&(xy[:,0]*np.sin(q[:,0])+xy[:,1]*np.cos(q[:,0])<=0.)


class Bound:
    """Lower bound for distance to the folded blade center within the optical model."""
    def __init__(self,coef,limits,intervals=512):
        c = coef[:,0]
        self.origin = c[:3].copy()
        _,lo,hi = limits[:,:5]
        s,e = np.meshgrid(np.linspace(lo[1],0.,intervals+1),np.linspace(lo[2],hi[2],intervals+1))
        radial = c[4]+c[5]*np.cos(s)+c[6]*np.sin(s)+c[7]*np.cos(s+e)+c[8]*np.sin(s+e)
        height = -c[5]*np.sin(s)+c[6]*np.cos(s)-c[7]*np.sin(s+e)+c[8]*np.cos(s+e)
        self.tree = cKDTree(np.column_stack((radial.ravel(),height.ravel())))
        l1,l2,l3,roll = [np.linalg.norm(c[k:k+2]) for k in (5,7,9,11)]
        self.slack = ((l1+l2)*(-lo[1])+l2*(hi[2]-lo[2]))/(2*intervals)
        # Include both the planar and lateral roll offsets near zero signed radius.
        self.relax = l3+2*roll+abs(c[3])+self.slack

    def distance(self,xyz):
        x = xyz-self.origin
        query = np.column_stack((-np.linalg.norm(x[:,:2],axis=1),x[:,2]))
        d = self.tree.query(query)[0].min()
        gap = np.linalg.norm(np.diff(x,axis=0),axis=1).max(initial=0.)
        return float(max(0.,d-self.relax-.5*gap))


def focus(arm,s,lo,hi):
    z = s.qmc.Sobol(5,seed=s.SEED).random_base2(19)
    limit = hi.copy()
    limit[1:3] = [0.,-.40]
    q = lo+z*(limit-lo)
    axis = s.body.basis(q,*arm.sign)
    return q,axis[:,:,:11]@arm.coef[:11,0],axis[:,:,3],axis[:,:,10],z[:,4],np.ones(len(q),bool)


def make_bank(arm,bank):
    xyz = arm.pose(bank[0])[:,:3]
    use = folded(bank[0],xyz,arm.coef[:3,0])
    return bank,cKDTree(bank[1]),cKDTree(xyz[use])


def stages(l,arm,bank,limits,initial,lead,path,window):
    b,tree,center = bank
    d = center.query(window[:,1:4])[0].min()
    try:
        hits = l.positions(path,b,tree,arm,np.r_[np.zeros(6),initial[:5]][None],limits)
    except ValueError as err:
        if 'need at least one array to concatenate' not in str(err):
            raise
        hits = np.empty((0,19))
    hits = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    drive = simple.candidates(hits,hits[:,7:12],limits,arm,l)
    pool = drive[advance.travel(drive,initial[:5],lead/60,l.S.SPEED)]
    def count(v):
        return int(folded(v[:,7:12],v[:,12:15],arm.coef[:3,0]).sum())
    return dict(center=float(d),face=count(hits),drive=count(drive),travel=count(pool),
                totals=[len(hits),len(drive),int(sum(pool[:,7]<0)),int(sum(pool[:,7]>=0))])


def roster(b):
    src = _read(base.ROOT/'results.json')['cases']
    main = [int(k) for k in src]
    positives = np.flatnonzero(b['outcome'][:,0].all(1)).tolist()
    assert len(main)==14 and len(positives)==48 and not set(main)&set(positives)
    return main+positives


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2362_face_access as g
    start = process_time()
    d,b,_,_,files = trial.archives()
    cuts = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = stand.setup(t)
    l = g.L
    flight = l.B.H.native.NativeBallFlight(arena)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    assert tuple(arm.sign)==(-1,-1)
    box = Bound(arm.coef,m.limits)
    limits = m.limits[1:,:5]
    banks = dict(stock=make_bank(arm,l.S.sample(arm,*limits)),focused=make_bank(arm,focus(arm,l.S,*limits)))
    files.update([Path(__file__),ROOT/'PROTOCOL.md',l.S.body.MODEL,base.ROOT/'results.json',
                  Path(l.B.H.native.__file__).with_suffix('.cpp')])
    files.update(Path(o.__file__) for o in (base,trial,advance,stand,simple,g,l,l.S,l.S.body,l.B.H.native,long))
    old = _read(base.ROOT/'results.json')['cases']
    rows = []
    paths = {}
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena):
        for i in roster(b)[slot::4]:
            s = cuts[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            c.restore(arena)
            p = flight.path(arena.ball,arena.velocity,arena.spin,1,bounced=bool(s['received']),horizon=1.1)
            p[:,0] -= (LEAD-b['start_pad'][i])/60
            path = p[(p[:,0]>=0.)&(p[:,2]>=-1.82)]
            window = path[(path[:,0]*60>=3)&(path[:,0]*60<=32)]
            wide = p[p[:,0]*60<=40]
            paths[str(i)] = wide
            assert len(window)>1
            row = dict(index=i,launch=int(d['launch'][i]),bound=box.distance(window[:,1:4]),
                       wide=box.distance(wide[:,1:4]),height=float(b['onset'][i,1]))
            for name,bank in banks.items():
                r = stages(l,arm,bank,m.limits,b['at_cue'][i],b['lead'][i],path,window)
                if name=='stock' and str(i) in old:
                    assert r['totals']==old[str(i)]['counts'][:4],(i,r,old[str(i)]['counts'])
                row[name] = r
            rows.append(row)
            print(i,round(row['bound'],3),row['stock']['travel'],row['focused']['travel'],flush=True)
    archive = ROOT/f'flight-{slot}.npz'
    np.savez_compressed(archive,coef=arm.coef,limits=m.limits,**paths)
    files.add(archive)
    _write(archive.with_suffix('.json'),dict(cpu=process_time()-start,rows=rows,slack=box.slack,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    with patch.object(BATCH,'ROOT',ROOT):
        BATCH.batch(run,'flight')
