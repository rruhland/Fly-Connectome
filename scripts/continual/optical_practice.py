"""CL240. Practice-only pose generation using public forecasts and travel limits."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import mount_access as access,workspace_motor as job,drive_transfer as prior
from .mount_access import native,history,stand,drive,cap,digest,_read,_write,advance,aim
from .drive_transfer import motor

ROOT = Path('artifacts/cl240_optical_practice')
NAMES = ('restricted','wide','loaded')


def path(f,lead):
    # Analytic short continuation to each sampled plane around the reference.
    rows = access.prior.trajectory(f,-1.94,-1.26)[::-1]
    ok = (rows[:,0]>.05)&(rows[:,0]*60<=lead+32)&(rows[:,3]>=.788)
    return rows[ok]


def plan(speed,arm,bank,tree,limits,f,initial,lead,clear):
    out = np.full((3,4,23),np.nan)
    p = path(f,lead)
    if len(p)<2:
        return out
    rows,ids = access.intersections(arm,bank,tree,limits,p,initial[:5])
    valid = advance.travel(rows,initial[:5],0.,speed.SPEED)
    if not valid.any():
        return out
    opts = aim.proposals(np.column_stack([rows[valid],ids[valid]]),speed,arm,limits)
    src = opts[:,19]
    opts = np.delete(opts,19,axis=1)
    safe = abs(opts[:,22])<=.7625
    cost = opts[:,21]+(opts[:,22]/.64)**2
    loaded = advance.travel(opts,initial[:5],0.,3.)
    checked = {}
    for h,mask in enumerate((src<access.N,np.ones(len(src),bool),loaded)):
        filled = set()
        ids = np.flatnonzero(safe&mask)
        for j in ids[np.argsort(cost[ids],kind='stable')]:
            r = opts[j]
            key = tuple(np.floor(r[[0,7,8,9,10,19]]*[30,4,5,5,5,2]).astype(int))
            if key in filled:
                continue
            if j not in checked:
                checked[j] = clear(r)
            if checked[j]:
                out[h,len(filled)] = r
                filled.add(key)
                if len(filled)==4:
                    break
    return out


def forecasts(files,b,m,r):
    obs = motor.Motor().observer
    inputs = native.practice.records(b,m,files)
    f = np.stack([obs.predict(base,x) for base,x,_,_ in inputs])
    np.testing.assert_allclose(f[103:],r['frozen'],atol=1.e-12,rtol=0.)
    return f


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt2190_speed_envelope as speed
    from scripts.experimental import tt29_arm_clearance as clearance
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',motor.BANK,speed.body.MODEL,Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (native,native.practice,native.trial,history,history.trial,stand,cap.cap,
               t,t.A,long,advance,aim,speed,speed.body,aim.inverse,aim.inverse.study,drive.T.u,drive.T,
               access,access.prior,access.prior.window,job,prior,prior.archive,motor,motor.cam,motor.path,clearance))
    b,m,r,d = prior.load(files)
    forecasts_all = forecasts(files,b,m,r)
    states = native.trial.cuts(d,files)
    a,body,sim,stock,guard = access.setup(t,core,np.zeros(3))
    arm = speed.body.Arm()
    arm.coef[:3,0] += stand.DELTA
    sample,tree = access.poses(arm,body.limits,speed)
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for i in range(slot,len(b['lead']),4):
            s = states[i]
            pad = b['start_pad'][i]
            lead = b['lead'][i]
            begin = 14-lead
            access.relocate(a,s,body,long,np.zeros(3))
            def clear(opt):
                return drive.T.u.static(a,guard,opt[7:12],opt[12:15],opt[15:18])[0]>=-.003
            targets = plan(speed,arm,sample,tree,body.limits,forecasts_all[i],b['at_cue'][i],lead,clear)
            options = targets.reshape(-1,23)
            ids = np.flatnonzero(np.isfinite(options[:,0]))
            original = m['u'][i,0] if i<103 else r['u'][i-103,5]
            u = np.tile(original[pad:],(len(ids)+1,1,1))
            if len(ids):
                u[1:,begin-pad:] = job.issue(options[ids],arm,lead,b['at_cue'][i,5:],body.limits)
            assert abs(u).max()<=.80000001
            unique,inv = np.unique(u,axis=0,return_inverse=True)
            result = job.evaluate(t,long,a,body,sim,s,14-pad,unique)
            y = result['outcome'][inv.ravel()]
            expected = m['outcome'][i,0] if i<103 else r['outcome'][i-103,5]
            approach = m['approach'][i,0] if i<103 else r['approach'][i-103,5]
            np.testing.assert_array_equal(result['approach'][inv.ravel()[0]],approach)
            assert y[0,0]==expected[0] and y[0].all()==expected.all()
            outcomes = np.zeros((12,3),bool)
            outcomes[ids] = y[1:]
            reached = np.full((12,19),np.nan)
            reached[ids] = result['approach'][inv.ravel()[1:]]
            rows.append(dict(index=i,target=targets,forecast=forecasts_all[i],outcome=outcomes.reshape(3,4,3),
                    approach=reached.reshape(3,4,19),branches=len(unique)+2*result['outcome'][:,0].sum()))
            if len(rows)%10==0:
                print(slot,len(rows),round(process_time()-start,2),flush=True)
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
