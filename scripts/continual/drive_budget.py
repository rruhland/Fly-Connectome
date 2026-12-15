"""CL149. Offline feasibility and paired native drive interventions."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import wrist_grid_score as grid, switched_access as drive, stand
from .wrist_grid import batch,records,_read,_write,digest

ROOT = Path('artifacts/cl149_drive_budget')
PLAN = ROOT/'PROTOCOL.md'
T = drive.T


def bounds(ref,limits,q,t):
    """Speed in radians per control. Reserve a two-control lead for tracking."""
    stride,lo,hi = limits[:,:5]
    step = stride*.8
    reach = step*np.maximum(0,t[:,None]-6)
    left = np.maximum(lo,ref[:5]-reach)
    right = np.minimum(hi,ref[:5]+reach)
    return np.maximum(np.maximum(-step,(q-right)/4),(lo-q)/2),np.minimum(
        np.minimum(step,(q-left)/4),(hi-q)/2)


def allocate(lever,lo,hi,request):
    """Minimum norm speed under one impulse equation and box bounds."""
    low = np.where(lever>0,lo,hi)
    high = np.where(lever>0,hi,lo)
    dot = lambda r: np.sum(lever*r,axis=1)
    valid = (lo<=hi).all(1)&(dot(low)<=request)&(dot(high)>=request)
    span = np.max(np.maximum(abs(lo),abs(hi))/np.maximum(abs(lever),1.e-10),axis=1)
    a,b = -span,span
    for _ in range(55):
        mid = (a+b)*.5
        under = dot(np.clip(mid[:,None]*lever,lo,hi))<request
        a,b = np.where(under,mid,a),np.where(under,b,mid)
    rates = np.clip(b[:,None]*lever,lo,hi)
    np.testing.assert_allclose(dot(rates)[valid],request[valid],atol=1.e-7)
    return valid,rates


def feasible(arm,rows,ref,limits):
    if not len(rows):
        return np.zeros(0,bool),np.empty((0,5))
    q = rows[:,7:12]
    lever = np.empty_like(q)
    for k in range(5):
        p = arm.pose(q+np.eye(5)[k]*1.e-5)
        n = p[:,3:]*np.sign(p[:,4:5])
        lever[:,k] = (.026-np.sum((rows[:,1:4]-p[:,:3])*n,axis=1))*1.e5
    t = 60*rows[:,0]
    valid,rates = allocate(lever*60,*bounds(ref,limits,q,t),rows[:,19]+.30)
    return valid&(t>=6.),rates


def ramp(ref,limits,q,t,rates):
    stride,lo,hi = limits[:,:5]
    current = np.broadcast_to(ref[:5],q.shape).copy()
    tape = np.empty((len(q),32,5))
    for j in range(32):
        goal = q+np.clip(j+3.-t[:,None],-4.,2.)*rates
        cmd = np.clip((goal-current)/stride,-.8,.8)
        current = np.clip(current+stride*cmd,lo,hi)
        tape[:,j] = cmd
    return tape


def options(g,arm,bank,tree,limits,a,guard,path,tick):
    q,ref = tick['q'][:5],tick['ref']
    l = g.L
    try:
        hits = l.positions(path,bank,tree,arm,np.r_[np.zeros(6),q][None],limits)
    except ValueError as exc:
        if 'need at least one array to concatenate' not in str(exc):
            raise
        hits = np.empty((0,19))
    hits = hits[(hits[:,0]*60>=3)&(hits[:,0]*60<=32)]
    pool = drive.early.practice.old.candidates(hits,hits[:,7:12],limits,arm,l)
    valid = np.max(abs(pool[:,7:12]-q),axis=1)<=l.S.SPEED*pool[:,0]
    rows = pool[valid]
    mask,rates = feasible(arm,rows,ref,limits)
    rank = np.argsort(drive.early.practice.old.cost(rows),kind='stable')
    tested = {}
    def choose(eligible):
        cells = set()
        result = []
        for j in rank[eligible[rank]]:
            r = rows[j]
            cell = tuple(np.floor((r[8:10]-limits[1,1:3])/.18))
            if cell in cells:
                continue
            if j not in tested:
                tested[j] = T.u.static(a,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
            if tested[j]:
                result.append(j)
                cells.add(cell)
                if len(cells)==12:
                    break
        return result
    old,new = choose(np.ones(len(rows),bool)),choose(mask)
    ids = np.union1d(old,new).astype(int)
    audit = np.array([len(hits),len(pool),len(rows),mask.sum(),len(old),len(new)])
    return rows[ids],np.isin(ids,old),np.isin(ids,new),mask[ids],rates[ids],audit


def trial(t,arena,sim,c,latch,u):
    result,pre = drive.extended(arena,sim,c,latch,u)
    ok = np.zeros((len(u),3),bool)
    ok[:,0] = result['legal']
    test = ok[:,0].copy()
    test[0] = True
    for j,dz in enumerate((-.001,.001),1):
        moved = t.A.shifted(arena,c,dz)
        ok[test,j] = drive.extended(arena,sim,moved,latch,u[test])[0]['legal']
    return dict(outcome=ok,approach=result['approach'],pre=pre,landing=result['landing'],exit=result['exit'])


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt2362_face_access as g,tt1432_long_cut as long
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,m,sim,stock = stand.setup(t)
    prior,_,files = grid.load()
    for model in (a.model,sim.model):
        grid.job.base.cap.opening.geometry(model,'stock')
    idx = {tuple(k):j for j,k in enumerate(prior['index'])}
    guard = ArmClearance(a.model)
    l = g.L
    flight = l.B.H.native.NativeBallFlight(a)
    arm = l.S.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    bank = l.S.sample(arm,*m.limits[1:,:5])
    tree = l.cKDTree(bank[1])
    files.update([PLAN,Path(__file__),l.S.body.MODEL])
    files.update(Path(o.__file__) for o in (grid,grid.job,drive,drive.early.practice.old,T,T.u,t.A,
                                            g,l,l.S,l.S.body,l.B.H.native,long,stand))
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for key,p,w,c,latch,first in records(slot,m,long,files):
            if not key[-1]:
                continue
            i = idx[tuple(key)]
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            path = g.path(flight,dict(leg=key[-1]),p,w)
            c.restore(a)
            opts,old,new,valid,rate,counts = options(g,arm,bank,tree,m.limits,a,guard,path,tick)
            u = prior['u'][i,:1]
            speeds = np.zeros((1,5))
            if len(opts):
                v,plain = drive.commands(tick,m.limits,arm,opts)
                alt = ramp(tick['ref'],m.limits,opts[valid,7:12],60*opts[valid,0],rate[valid])
                speeds = np.vstack([speeds,v,rate[valid]])
                u = np.vstack([u,plain,alt])
            obs = trial(t,a,sim,c,latch,u)
            np.testing.assert_array_equal(obs['approach'][0],prior['approach'][i,0])
            np.testing.assert_array_equal(obs['outcome'][0],prior['outcome'][i,:,0])
            rows.append(dict(index=np.full(len(u),i),counts=np.tile(counts,(len(u),1)),rate=speeds,
                       target=np.vstack([np.full((1,21),np.nan),opts,opts[valid]]),
                       old=np.r_[False,old,old[valid]],new=np.r_[False,new,new[valid]],
                       role=np.repeat([0,1,2],[1,len(opts),valid.sum()]),
                       pair=np.r_[-1,np.arange(len(opts)),np.flatnonzero(valid)],
                       **obs))
            print(slot,i,counts.tolist(),len(u),round(process_time()-start,1),flush=True)
    path = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(path,**{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})
    files.add(path)
    _write(path.with_suffix('.json'),dict(cpu=process_time()-start,
           pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    a.close()
    stock.close()


if __name__=='__main__':
    with patch.object(batch,'ROOT',ROOT):
        batch.batch(run,'trial')
