"""CL184. Offline teacher, native future flight plus alternative approach postures."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import native_discovery as source, high_window as window, opening
from .native_discovery import trial,advance,stand,LEAD,_read,_write,digest

ROOT = Path('artifacts/cl184_early_faces')
INDEX = (7,13,15,26,29,53,55,17)
ROLES = ('ref','static','static_late','moving','moving_late')
drive = advance.a
simple = drive.early.practice.old


def dot(x,y):
    return np.sum(x*y,axis=1)


def crossing(arm,rows,rates,path):
    # Intersect the incoming flight with the moving face over +/- two control intervals.
    def gap(dt):
        t = rows[:,0]+dt/60
        b = np.column_stack([np.interp(t,path[:,0],v) for v in path[:,1:7].T])
        pose = arm.pose(rows[:,7:12]+dt[:,None]*rates)
        n = pose[:,3:]*np.sign(pose[:,4:5])
        d = b[:,:3]-pose[:,:3]
        return dot(n,d)-.026,d,n,b
    left,right = np.full(len(rows),-2.),np.full(len(rows),2.)
    valid = (gap(left)[0]>0)&(gap(right)[0]<=0)
    for _ in range(12):
        mid = (left+right)*.5
        positive = gap(mid)[0]>0.
        left,right = np.where(positive,mid,left),np.where(positive,right,mid)
    t = (left+right)*.5
    _,offset,n,b = gap(t)
    radius = np.linalg.norm(offset-.026*n,axis=1)
    # Derivative of signed gap includes rotation at the point of impact.
    relative = (gap(t-.01)[0]-gap(t+.01)[0])*3000.
    out = b[:,3:]+1.935*relative[:,None]*n+[0.,.25,-.27]
    dt = (out[:,2]+np.sqrt(np.maximum(0.,out[:,2]**2+19.62*(b[:,2]-.78))))/9.81
    land = b[:,:2]+out[:,:2]*(dt/(1+.09*dt*np.linalg.norm(out,axis=1)))[:,None]
    net = -b[:,1]/np.maximum(.01,out[:,1]-.10)
    h = b[:,2]+net*(out[:,2]-4.905*net)
    valid &= (radius<=.076)&(relative>0.)&(out[:,1]>0.)&(rows[:,0]+t/60>=path[0,0])
    valid &= rows[:,0]+t/60<=path[-1,0]
    cost = ((radius/.065)**2+(land[:,0]/.76)**2+((land[:,1]-.65)/.68)**2
            +np.maximum(0.,1.-h)*12)
    return np.where(valid,cost,np.inf)


def select(g,arm,bank,tree,limits,arena,guard,paths,q,lead):
    l = g.L
    try:
        hits = l.positions(paths[0],bank,tree,arm,np.r_[np.zeros(6),q][None],limits)
    except ValueError as exc:
        if 'need at least one array to concatenate' not in str(exc):
            raise
        hits = np.empty((0,19))
    hits = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    viable = simple.candidates(hits,hits[:,7:12],limits,arm,l)
    pool = viable[advance.travel(viable,q,lead/60,l.S.SPEED)]
    rates = np.array([drive.T.drive(arm,r) for r in pool]).reshape(-1,5)
    cost = simple.cost(pool)
    moving = np.full(len(pool),np.inf)
    if len(pool) and all(len(p) for p in paths):
        moving = np.maximum.reduce([crossing(arm,pool,rates,p) for p in paths])
    checked = {}
    def choose(score):
        taken, choices = set(),[]
        for j in np.argsort(score,kind='stable'):
            row = pool[j]
            key = tuple(np.floor((row[8:10]-limits[1,1:3])/.18))
            if key in taken:
                continue
            if j not in checked:
                checked[j] = drive.T.u.static(arena,guard,row[7:12],row[12:15],row[15:18])[0]>=-.003
            if checked[j]:
                choices.append(j)
                taken.add(key)
                if len(taken)==16:
                    break
        return np.array(choices,dtype=int)
    first,second = choose(cost),choose(np.where(np.isfinite(moving),moving,1e8+cost))
    assert len(first)==len(second)
    ids = np.r_[first,second]
    counts = [len(hits),len(viable),len(pool),np.isfinite(moving).sum(),len(first),len(set(first)&set(second))]
    return pool[ids],rates[ids],cost[ids],moving[ids],counts


def run(core):
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2362_face_access as g
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    d,b,_,_,files = trial.archives()
    bank0,ix = source.initial(d,b)
    assert set(INDEX)<=set(ix[~bank0['outcome'][ix,:,0].any(1)])
    memory = trial.cuts(d,files)
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        arena,m,sim,stock = stand.setup(t)
    opening.geometry(arena.model,'stock')
    guard = ArmClearance(arena.model)
    l = g.L
    flight = l.B.H.native.NativeBallFlight(arena)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    files.update([Path(__file__),ROOT/'PROTOCOL.md',l.S.body.MODEL,source.ROOT/'results.json'])
    files.update(Path(o.__file__) for o in (opening,source,trial,advance,window,stand,t.A,g,l,l.S,l.S.body,
             l.B.H.native,long,drive,simple,drive.T,drive.T.u))
    rows = []
    with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),patch.object(advance,'LEAD',LEAD),
          patch.object(window,'LEAD',LEAD),patch.object(drive,'extended',advance.extended)):
        for i in INDEX:
            s = memory[i]
            args = (np.zeros_like(m.actor.gain),s['q'],s['prev'],s['ref'],m.limits[0])
            c = long.P.cache._Cut(s['state'],bool(s['received']),args)
            assert b['start_pad'][i]==0
            lead = int(b['lead'][i])
            c.restore(arena)
            paths = []
            for dz in (0.,-.001,.001):
                p = flight.path(arena.ball+[0.,0.,dz],arena.velocity,arena.spin,1,bounced=bool(s['received']),horizon=.92)
                p[:,0] -= LEAD/60
                paths.append(p[(p[:,0]>=0.)&(p[:,2]>=-1.82)])
            targets,rates,static,moving,counts = select(g,arm,bank,tree,m.limits,arena,guard,paths,b['at_cue'][i,:5],lead)
            n = len(targets)//2
            tapes = [b['u'][i,:1]]
            if n:
                for chosen in (slice(None,n),slice(n,None)):
                    for when in (lead,0):
                        tapes.append(window.movement(s['ref'],m.limits,tapes[0][0,:LEAD],targets[chosen],rates[chosen],when))
            u = np.concatenate(tapes)
            assert np.max(abs(u))<.800000001
            obs = drive.measure(t,arena,sim,c,bool(s['latch']),u)
            np.testing.assert_array_equal(obs['approach'][0],b['approach'][i,0])
            np.testing.assert_array_equal(obs['survived'][0,4],b['outcome'][i,0,0])
            def paired(v):
                return np.concatenate([np.full((1,*v.shape[1:]),np.nan),v[:n],v[:n],v[n:],v[n:]])
            rows.append(dict(index=np.full(len(u),i),role=np.r_[0,np.repeat(np.arange(1,5),n)],
                             counts=np.tile(counts,(len(u),1)),u=u,target=paired(targets),rate=paired(rates),
                             static=paired(static),moving=paired(moving),**obs))
            print(i,counts,obs['survived'].all(1).sum(),round(process_time()-start,1),flush=True)
    path = ROOT/'responses.npz'
    np.savez_compressed(path,limits=m.limits,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    arena.close()
    stock.close()


if __name__=='__main__':
    run(int(sys.argv[1]))
