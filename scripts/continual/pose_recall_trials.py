"""CL241. Export direct action prototypes from practice, verify and execute."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import pose_recall as learner,optical_practice_score as prior
from .optical_practice import native,job,access,cap,advance,stand,drive,digest,_read,_write,motor

ROOT = Path('artifacts/cl241_aim_memory')
BANK = ROOT/'memory.npz'


def examples(f,targets,y,initial,limits,arm):
    assert len(f)==len(targets)==len(y)==len(initial)==103
    i,h = np.where(np.isfinite(targets[...,0]))
    r = targets[i,h]
    assert len(r)==380
    q = r[:,7:12]
    n = r[:,15:18]
    v = r[:,4:7]
    jac = np.stack([arm.tangent(goal) for goal in q])
    jac[:,3:] *= np.sign(arm.pose(q)[:,4,None,None])
    jac = np.concatenate([jac,np.column_stack((-v,np.zeros_like(v)))[:,:,None]],axis=2)
    prior_cov = np.diag(learner.SCALES**2)
    noise = np.diag([.025**2]*3+[.055**2]*3)
    transpose = prior_cov@jac.transpose(0,2,1)
    metric = np.linalg.inv(jac@transpose+noise)
    impulse = 1.935*(r[:,19]-(n*v).sum(1))
    rate = np.stack([drive.T.drive(arm,row) for row in r])
    out = dict(source=i,forecast=f[i],goal=q,normal=n,v=v,t=r[:,0],x=r[:,1:4],impulse=impulse,
          metric=metric,readout=transpose@metric,won=y[i,h,0],stable=y[i,h].all(1),
          rate=rate,limits=limits)
    assert np.all(impulse>0.)
    return out


def export():
    from scripts.experimental import tt1065_rotary_transfer as body
    files = {motor.BANK,body.MODEL,ROOT/'PROTOCOL.md',Path(__file__),prior.ROOT/'results.json'}
    files.update(Path(o.__file__) for o in (body,prior,prior.job,learner,job,drive.T,access.prior.window))
    b,_,_,d,_ = prior.load(files)
    model = motor.Motor()
    arm = body.Arm()
    arm.coef[:3,0] += stand.DELTA
    r = d['target'][:103,2]
    bank = examples(d['forecast'][:103],r,d['outcome'][:103,2],b['at_cue'][:103],model.limits,arm)
    j = 0
    for i,rows in enumerate(r):
        valid = rows[np.isfinite(rows[:,0])]
        if not len(valid):
            continue
        ref = b['at_cue'][i,5:]
        lead = b['lead'][i]
        check = job.issue(valid,arm,lead,ref,model.limits)
        for u in check:
            direct = learner.motion(bank['goal'][j],bank['rate'][j],bank['t'][j]*60,ref,model.limits,32+lead)
            np.testing.assert_allclose(direct,u,rtol=0.,atol=1.e-12)
            j += 1
    np.savez_compressed(BANK,**bank)
    files.add(BANK)
    _write(ROOT/'export.json',dict(size=j,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


def read(files):
    meta = ROOT/'export.json'
    files.update([meta,BANK])
    assert all(digest(k)==v for k,v in _read(meta)['pins'].items())
    with np.load(BANK) as f:
        return dict(f)


def run(slot,core):
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (native,native.trial,stand,cap.cap,t,t.A,long,advance,advance.a,
                                             learner,job,access,prior.job.prior))
    b,m,r,d = prior.job.prior.load(files)
    states = native.trial.cuts(d,files)
    bank = read(files)
    a,body,sim,stock,_ = access.setup(t,core,np.zeros(3))
    rows = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
        for j in range(slot,52,4):
            i = j+103
            pad,begin = b['start_pad'][i],14-b['lead'][i]
            f = r['frozen'][j]
            cmd,ids = map(np.stack,zip(*(learner.issue(bank,f,b['at_cue'][i],k,46-begin) for k in learner.ROLES)))
            u = np.tile(r['u'][j,5,pad:],(1+len(ids),1,1))
            u[1:,begin-pad:] = cmd
            assert abs(u).max()<=.80000001
            unique,inv = np.unique(u,axis=0,return_inverse=True)
            out = job.evaluate(t,long,a,body,sim,states[i],14-pad,unique)
            y = out['outcome'][inv.ravel()]
            approach = out['approach'][inv.ravel()]
            np.testing.assert_array_equal(y[0],r['outcome'][j,5])
            np.testing.assert_array_equal(approach[0],r['approach'][j,5])
            rows.append(dict(index=i,ids=ids,outcome=y,approach=approach,u=np.pad(u,((0,0),(pad,0),(0,0))),
                             branches=len(unique)+2*out['outcome'][:,0].sum()))
    a.close()
    stock.close()
    dest = ROOT/f'trial-{slot}.npz'
    np.savez_compressed(dest,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    files.add(dest)
    _write(dest.with_suffix('.json'),dict(cpu=process_time()-start,
        pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    if not BANK.exists():
        export()
    with patch.object(cap.cap,'ROOT',ROOT):
        cap.cap.batch(run,'trial')
