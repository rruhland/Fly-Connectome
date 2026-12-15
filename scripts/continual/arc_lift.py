"""CL066. Trade reach for height on the elbow arc and meet the ball earlier."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import support as b, authority, reach
from .live_score import _read,_write,digest

ROOT = Path('artifacts/cl066_arc_lift')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'motions.npz'
ROLES = ('ordinary','offset','spatial','uncalibrated','full','late')
BEND = np.array([0.,0.,.50,-.50,0.])


def deficit(arm,q):
    # Sagittal projection with fixed pan, roll and total bend. Distal terms cancel.
    lengths = arm.coef[5:9:2,0]+1j*arm.coef[6:9:2,0]
    v = np.exp(1j*arm.sign[1]*np.cumsum(q[...,1:3],axis=-1))@lengths
    return abs(v+.060j)-np.abs(lengths).sum()


def mirror(q):
    return np.array([1. if q[0]>0 else -1.,1.,1.,1.,1. if q[0]>0 else -1.])


def calibrate(policy,launches):
    rows = _read(reach.phase.base.ROOT/'cases.json')['rows']
    with np.load(authority.DATA) as f,np.load(reach.phase.base.DATA) as op:
        errors,ids = [],[]
        for j,i in enumerate(f['index']):
            if i<61:
                continue
            assert rows[i]['launch'] not in launches
            ids.append(int(i))
            pose,eta = policy(op['onset'][i])
            np.testing.assert_allclose(eta,f['eta'][j])
            center = reach.center(pose,op['z'][i,-1])
            error = f['encoder'][j,0,int(eta)-1]-center
            errors.append(error*mirror(pose))
    assert len(ids)==83 and np.isfinite(errors).all()
    return np.median(errors,axis=0),ids


def offset(arm,q,vx,vy):
    pose = arm.pose(q)[0]
    lifted = q+BEND
    z = arm.pose(lifted)[0]
    speed = max(2.,.88*abs(vy))
    tang = arm.tangent(lifted)[:,[0,3,4]]
    # Earlier contact also changes x by -vx * dy / speed.
    weights = np.array([[1.,vx/speed,0.,0.,0.,0.],
                        [0.,0.,0.,.3,0.,0.],
                        [0.,0.,0.,0.,0.,.3]])
    mat = weights@tang
    comp = np.linalg.solve(mat.T@mat+1.e-4*np.eye(3),mat.T@weights@(pose-z))
    delta = BEND.copy()
    delta[[0,3,4]] += np.clip(comp,-.25,.25)
    shift = arm.pose(q+delta)[0]-pose
    return delta,float(np.clip(60*shift[1]/speed,0.,2.)),shift


def make(player,bank,arm,tick,limits,calibration):
    q,eta = player.Q.K.predict(tick['x'],bank)
    v = player.W.M.key(tick,bank['center'])
    model = {name:bank['motor_'+name] for name in ('base','x','coef')}
    z = player.Q.L.infer(v,model)[0]
    center = reach.center(q,z)
    vx,vy = tick['x'][3:5]
    raw,rt,_ = offset(arm,center,vx,vy)
    delta,dt,pred = offset(arm,center+calibration*mirror(q),vx,vy)
    def drive(change,delay):
        # Hold the original stroke polarity even if a small pan offset crosses zero.
        pose = q+change
        if (pose[0]>0)!=(q[0]>0):
            pose[0] = np.copysign(1.e-9,q[0])
        return player.Q.T.motion(tick['ref'],limits,pose,eta+delay,z)
    u = np.concatenate([drive(h,t) for h,t in ((0.,0.),(BEND,0.),(delta,0.),
                                               (raw,-rt),(delta,-dt),(delta,dt))])
    np.testing.assert_array_equal(u[0],player.gesture(tick,limits,bank,1))
    assert abs(u).max()<=.8
    return u,eta,delta,dt,pred


def run():
    sys.setrecursionlimit(5000)
    start = process_time()
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from scripts.experimental import tt2054_live_policy as player,tt1065_rotary_transfer as body
    with np.load(b.DATA) as f,np.load(player.BANK) as g:
        old,bank = dict(f),dict(g)
    checks = [b.ROOT/'checks.json',authority.ROOT/'cases.json',reach.phase.base.ROOT/'cases.json']
    for f in checks:
        assert all(digest(k)==v for k,v in _read(f)['pins'].items())
    correction,ids = calibrate(lambda x:player.Q.K.predict(x,bank),set(old['launch']))
    arm = body.Arm()
    low,m,sim,stock = b.stand.setup(t)
    files = {PLAN,b.DATA,DATA,authority.DATA,body.MODEL,reach.phase.base.DATA,player.BANK,*checks,Path(__file__)}
    files.update(Path(obj.__file__) for obj in (b,body,t.C.R,reach,player,player.Q.T))
    saved = []
    with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(low):
        for i,(key,p,w,c,latch,_) in enumerate(b.records(m,long,files)):
            np.testing.assert_array_equal(key,old['index'][i])
            if old['forecast'][i,1]<=1.04:
                continue
            tick = {z:np.asarray(v) for z,v in w['ticks'][0].items()}
            u,eta,delta,dt,pred = make(player,bank,arm,tick,m.limits,correction)
            np.testing.assert_array_equal(u[0],old['u'][i])
            out,trace = t.C.R.trial(low,sim,c,latch,u)
            y = out['legal'].astype(bool)
            np.testing.assert_allclose(old['approach'][i,0],out['approach'][0],atol=1.e-10)
            assert y[0]==old['win'][i,0]
            stress = np.zeros((len(y),2),bool)
            if y.any():
                for j,dz in enumerate((-.001,.001)):
                    alt = t.A.shifted(low,c,dz)
                    stress[y,j] = t.D.score(low,sim,alt,latch,u[y])['legal']
            np.testing.assert_array_equal(stress[0],old['stress'][i,0])
            saved.append(dict(index=i,u=u,delta=delta,eta=eta,advance=dt,pred=pred,win=y,stress=stress,
                         approach=out['approach'],departure=out['exit'],encoder=trace[:,:,6:11]))
            print(i,y.astype(int),stress.all(1).astype(int),flush=True)
    np.savez_compressed(DATA,**{k:np.stack([d[k] for d in saved]) for k in saved[0]})
    _write(ROOT/'checks.json',dict(cpu=process_time()-start,correction=correction.tolist(),ids=ids,
          pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))
    low.close()
    stock.close()


if __name__=='__main__':
    run()
