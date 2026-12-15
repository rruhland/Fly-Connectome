"""CL237. Compare earlier forward interception with borrowing the demonstrated depth."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import low_aim as aim,drive_switch as job
from .low_aim import inverse,drive,window,stand,advance,cap,digest,_write,_read
from .drive_switch import history,native,motor

ROOT = Path('artifacts/cl237_intercept_depth')


def selected(f):
    return (f[:,1]<1.)&(f[:,5]<0.)


def bands(params,meta):
    depth = params['x'][meta[:,0].astype(int),1]
    return ((-1.50,-1.43),(depth.min(),depth.max()))


def trajectory(f,lo,hi):
    x,z,t,vx,vy,vz = f
    initial = np.array([x,motor.path.PLANE,z]),np.array([vx,vy,vz]),t
    rows = []
    for y in np.linspace(lo,hi,64,endpoint=False)+(hi-lo)/128:
        p,v,dt = motor.path.cross(*initial,y)
        rows.append(np.r_[dt,p,v])
    return np.stack(rows)


def propose(s,arm,sample,tree,limits,f,band,q,clear):
    path = trajectory(f,*band)
    counts = []
    targets = []
    for group in np.split(path,4):
        # Avoid extrapolating a face solution through the playing surface.
        valid = group[(group[:,3]>=.78)&(group[:,0]>.05)]
        poses = list(inverse.faces(arm,sample,tree,limits,valid))
        hits = np.vstack(poses) if poses else np.empty((0,19))
        reachable = hits[advance.travel(hits,q,0.,s.SPEED)]
        options = aim.proposals(reachable,s,arm,limits) if len(reachable) else np.empty((0,23))
        cost = options[:,21]+(options[:,22]/.64)**2
        best = next((options[j] for j in np.argsort(cost,kind='stable') if clear(options[j])),None)
        counts.append([len(valid),len(hits),len(reachable),len(options),int(best is not None)])
        targets.append(best if best is not None else np.full(23,np.nan))
    return np.stack(targets),np.array(counts)


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2190_speed_envelope as speed
    from scripts.experimental.tt29_arm_clearance import ArmClearance
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,speed.body.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (job,native,history,history.trial,stand,cap.cap,t,t.A,long,
            advance,advance.a,aim,speed,speed.body,inverse,inverse.study,drive.T,drive.T.u,window,motor.path))
    test,_ = history.load(files)
    paths = motor.Motor().params
    cuts = native.checked(native.PREV/f'cuts-{slot}.npz',files)
    cases = {tuple(v):{k:x[i] for k,x in cuts.items()} for i,v in enumerate(cuts['index'])}
    setup = t.L.setup
    with patch.object(t.L,'setup',lambda _:setup(core)):
        a,body,sim,stock = stand.setup(t)
    guard = ArmClearance(a.model)
    arm = speed.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    sample = tuple(r[:2**18] for r in speed.sample(arm,*body.limits[1:,:5]))
    tree = inverse.cKDTree(sample[1])
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in np.flatnonzero(selected(test['forecast'])):
            ix = tuple(test['index'][i])
            if ix[0]%4!=slot:
                continue
            s = cases.pop(ix)
            lead = test['lead'][i]
            n = lead+32
            def clear(r):
                return drive.T.u.static(a,guard,r[7:12],r[12:15],r[15:18])[0]>=-.003
            bands_i = bands(paths,test['meta'][i])
            assert bands_i[1][1]<-1.53
            variants = [propose(speed,arm,sample,tree,body.limits,test['forecast'][i],band,
                                s['q'][:5],clear) for band in bands_i]
            targets,count = map(np.concatenate,zip(*variants))
            ids = np.flatnonzero(np.isfinite(targets[:,0]))
            proposals = np.full((8,46,5),np.nan)
            if len(ids):
                r = targets[ids].copy()
                rates = np.stack([drive.T.drive(arm,opt) for opt in r])
                r[:,0] -= lead/60
                with patch.object(window,'LEAD',lead):
                    proposals[ids,:n] = window.movement(s['ref'],body.limits,None,r,rates,lead)
            u = np.concatenate((test['commands'][i,:4,:n],proposals[ids,:n]))
            assert abs(u).max()<=.80000001
            _,approach,y = job.evaluate(t,long,a,sim,body,s,lead,u,1.)
            np.testing.assert_array_equal(approach[:4],test['approach'][i,:4])
            np.testing.assert_array_equal(y[:4,0],test['outcome'][i,:4,0])
            np.testing.assert_array_equal(y[:4].all(1),test['outcome'][i,:4].all(1))
            result = np.zeros((8,3),bool)
            result[ids] = y[4:]
            obs = np.full((8,19),np.nan)
            obs[ids] = approach[4:]
            rows.append(dict(index=i,bands=bands_i,count=count,target=targets,u=proposals,approach=obs,outcome=result))
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
