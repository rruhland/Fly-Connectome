"""CL238. Offline face access on actual no-arm flights at four fixed stands."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from scipy.spatial import cKDTree
from . import intercept_depth as prior
from .intercept_depth import history,native,cap,stand,advance,aim,drive,digest,_read,_write

ROOT = Path('artifacts/cl238_mount_access')
MOVES = np.array([[0.,0.,0.],[0.,0.,-.05],[0.,0.,-.10],[0.,-.05,-.05]])
KEEP = 8
N = 2**17


def poses(arm,limits,speed):
    bank = speed.sample(arm,*limits[1:,:5])
    # Add folded shapes with a broad wrist pitch and the full joint box.
    folded = aim.inverse.study.focus(arm,speed,*limits[1:,:5])
    a = tuple(np.concatenate((r[:N],extra[:N],r[-N:])) for r,extra in zip(bank,folded))
    return a,cKDTree(a[1])


def at(path,t):
    idx = np.clip(np.searchsorted(path[:,0],t),1,len(path)-1)
    a,b = path[idx-1,:7],path[idx,:7]
    return a+((t-a[:,0])/(b[:,0]-a[:,0]))[:,None]*(b-a)


def intersections(arm,bank,tree,limits,path,initial):
    # Every possible collision is near some sampled ball position.
    points = np.vstack((path[::6,1:4],path[-1,1:4]))
    radius = .090+np.linalg.norm(np.diff(points,axis=0),axis=1).max()/2
    ids = np.unique(np.concatenate(tree.query_ball_point(points,radius)).astype(int))
    empty = np.empty((0,19))
    if not len(ids):
        return empty,ids
    poses,centers,lat,vert,z,_ = bank
    target = centers[ids]
    q = poses[ids].copy()
    t = np.interp(-target[:,1],-path[:,2],path[:,0])
    guess = at(path,t)
    aim_v = np.stack((-guess[:,1]/.45,np.full(len(t),5.),
                      (.78-guess[:,3])/.45+4.905*.45),axis=1)-guess[:,4:7]-[0.,.25,-.27]
    phi = np.arctan2((vert[ids]*aim_v).sum(1),(lat[ids]*aim_v).sum(1))
    roll = phi-np.arctan2(*arm.coef[-2:,1][::-1])+.46*(z[ids]-.5)
    options = roll[:,None]+np.pi*np.arange(-2,4)
    d = np.where((options>=limits[1,4])&(options<=limits[2,4]),abs(initial[4]-options),np.inf)
    q[:,4] = options[np.arange(len(ids)),d.argmin(1)]
    p = arm.pose(q)
    c,n = p[:,:3],p[:,3:]*np.sign(p[:,4:5])
    for _ in range(4):
        v = (n*guess[:,4:7]).sum(1)
        err = (n*(guess[:,1:4]-c)).sum(1)-.026
        t = np.clip(t-err/np.minimum(v,-.45),path[0,0],path[-1,0])
        guess = at(path,t)
    gap = guess[:,1:4]-c-.026*n
    radius = np.linalg.norm(gap,axis=1)
    ok = (radius<=.076)&(abs((gap*n).sum(1))<1.e-4)&((n*guess[:,4:7]).sum(1)<-.45)
    return np.column_stack([guess[ok],q[ok],c[ok],n[ok],radius[ok]]),ids[ok]


def screen(speed,arm,bank,tree,limits,path,q,guard,a):
    rows,ids = intersections(arm,bank,tree,limits,path,q)
    groups = (ids<N,np.ones(len(ids),bool))
    targets = np.full((2,KEEP,23),np.nan)
    counts = np.zeros((2,4),int)
    valid = advance.travel(rows,q,0.,speed.SPEED)
    for h,sub in enumerate(groups):
        counts[h,:2] = sub.sum(),(sub&valid).sum()
    if not valid.any():
        return counts,targets
    # Preserve the originating sample index across the CL220 drive filter.
    opts = aim.proposals(np.column_stack([rows[valid],ids[valid]]),speed,arm,limits)
    source = opts[:,19]
    opts = np.delete(opts,19,axis=1)
    suitable = abs(opts[:,22])<=.7625
    cost = opts[:,21]+(opts[:,22]/.64)**2
    tested = {}
    for h,sub in enumerate((source<N,np.ones(len(source),bool))):
        idx = np.flatnonzero(suitable&sub)
        counts[h,2] = len(idx)
        filled = set()
        for j in idx[np.argsort(cost[idx],kind='stable')]:
            r = opts[j]
            key = tuple(np.floor(r[[0,7,8,9,10,19]]*[30,4,5,5,5,2]).astype(int))
            if key in filled:
                continue
            if j not in tested:
                tested[j] = drive.T.u.static(a,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
            if tested[j]:
                targets[h,len(filled)] = r
                filled.add(key)
                if len(filled)==KEEP:
                    break
        counts[h,3] = len(filled)
    return counts,targets


def relocate(a,s,body,long,move):
    import mujoco
    args = (np.zeros_like(body.actor.gain),s['q'],s['prev'],s['ref'],body.limits[0])
    cut = long.P.cache._Cut(s['state'],bool(s['received']),args)
    cut.restore(a)
    j = a.model.joint('learner_paddle_free').qposadr[0]
    a.data.qpos[j:j+3] += move
    new = type(cut).capture(a,args)
    mujoco.mj_forward(a.model,a.data)
    return dict(s,state=new.state)


def setup(t,core,move):
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    factory = t.L.setup
    with patch.object(t.L,'setup',lambda _:factory(core)),patch.object(stand,'DELTA',stand.DELTA+move):
        a,body,sim,stock = stand.setup(t)
    guard = ArmClearance(a.model)
    support = a.model.geom('cl026_support').id
    assert support in sim.second and support in guard.second
    return a,body,sim,stock,guard


def shoulder(a):
    import mujoco
    pan = a.model.joint('learner_shoulder_pan')
    idx = a.model.body('learner_shoulder').id
    table = a.model.geom('table').id
    gaps = []
    for v in np.linspace(*pan.range,181):
        a.data.qpos[pan.qposadr[0]] = v
        mujoco.mj_forward(a.model,a.data)
        gaps.append(min(mujoco.mj_geomDistance(a.model,a.data,int(i),table,.2,None)
                        for i in np.flatnonzero(a.model.geom_bodyid==idx)))
    return min(gaps)


def cases(files):
    cuts = {}
    for k in range(4):
        data = native.checked(native.PREV/f'cuts-{k}.npz',files)
        cuts.update({tuple(v):{key:a[i] for key,a in data.items()} for i,v in enumerate(data['index'])})
    return cuts


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2190_speed_envelope as speed
    from scripts.experimental import tt29_partner_fast as physics,tt29_arm_clearance as clearance
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',speed.body.MODEL,Path(physics.__file__).with_suffix('.cpp')}
    files.update(Path(o.__file__) for o in (native,history,history.trial,stand,cap.cap,t,t.A,long,advance,
                 aim,speed,speed.body,aim.inverse,aim.inverse.study,drive.T.u,physics,clearance))
    test,_ = history.load(files)
    cuts = cases(files)
    move = MOVES[slot]
    a,body,sim,stock,guard = setup(t,core,move)
    gap = shoulder(a)
    flight = physics.NativeBallFlight(a)
    arm = speed.body.Arm()
    arm.coef[:3,0] += stand.DELTA+move
    sample,tree = poses(arm,body.limits,speed)
    rows = []
    for i,ix in enumerate(test['index']):
        s = relocate(a,cuts[tuple(ix)],body,long,move)
        faults = len(guard.violations(a.data,update=False))
        path = flight.path(a.ball,a.velocity,a.spin,1,bounced=bool(s['received']),horizon=1.1)
        path = path[(path[:,0]*60<=32+test['lead'][i])&(path[:,2]>=-1.94)&(path[:,2]<=-1.26)]
        assert len(path)>1 and np.all(np.diff(path[:,2])<0)
        counts,targets = screen(speed,arm,sample,tree,body.limits,path,s['q'][:5],guard,a)
        rows.append(dict(index=i,counts=counts,targets=targets,faults=faults))
        if i%10==0:
            print(slot,i,counts[:,-1],round(process_time()-start,1),flush=True)
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,move=move,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(shoulder=gap,cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
