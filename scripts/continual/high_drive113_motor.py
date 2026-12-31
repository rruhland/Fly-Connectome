"""CL2113. Transfer measured native endpoint motion into a shared optical readout."""
from pathlib import Path
from time import process_time
import sys
from unittest.mock import patch
import numpy as np

from . import high_drive113_calibrate as offset
from .high_drive113_calibrate import prior, ROOT, TRAIN, skill, fit, old, match, checked, save
from .high_drive113_teacher import ball, prepared, dot

OUT = ROOT/"motor.json.gz"
UNITS = np.array([.10,.08,.05,.09,.10,.007,.004,.005,.016,.006,.62])
RADIUS = .15
STEPS = 12


def trace(court,state,batch):
    """Read only the contact clock and the history of arm poses for the fit."""
    a = court.native
    micro = 8
    frames = court.replay.model.HORIZON
    cut = court.body.restore(state,a,court.hand,court.long)
    tape = np.zeros((len(batch),frames,5))
    tape[:,:46] = batch
    poses = None
    fn = old.shadow.compiled(frames)
    def reader(*args):
        nonlocal poses
        count,horizon,n = args[3:6]
        assert (count,n)==(len(tape),micro)
        poses = np.full((count,n*horizon,a.model.nq),np.nan)
        fn(*args,poses.ctypes.data,poses.size)
    with patch.multiple(court.long.C,N=frames,compiled=lambda:reader):
        g = court.long.P.E.measure(court.env[1],cut.args,tape)
    t = np.rint(g["approach"][:,0]*480.).astype(int)
    ix = np.arange(len(tape))
    assert min(t)>8
    # Use the last pose before contact and three prior native velocity samples.
    history = poses[:,:,a._arm_ids[1][0][:5]]
    q = history[ix,t-2]
    dq = (q-history[ix,t-5])*(8./3.)
    return np.column_stack(((t-1)/8.,q,dq,g["legal"],g["approach"][:,18]))


def motor(court,r,z):
    batch = np.stack([skill.motion.drive(code,r["ref"],r["tape"][0],r["limits"])
                      for code in skill.decode(r["f"],z)])
    return trace(court,fit.state(r),batch)


def feedback(achieved,paths,held,body,shift):
    """Infer a continuous contact near the observed one using arm velocity."""
    t = achieved[:,:,0:1].reshape(-1,1)
    index = np.repeat(np.arange(len(achieved)),achieved.shape[1])
    q = achieved[:,:,1:6].reshape(-1,5)
    v = achieved[:,:,6:11].reshape(-1,5)

    def pose(dt):
        p = ball(paths,index,t+dt)
        q0 = q+v*dt
        arm,nxt = np.split(body.pose(np.vstack((q0,q0+.01*v))),2)
        normal = -arm[:,3:]
        gap = p[:,1:4]-arm[:,:3]-shift
        rate = (nxt-arm)*6000.
        push = dot(rate[:,:3],normal)+dot(gap,rate[:,3:])
        return p,normal,gap,push
    p,n,gap,push = pose(0.)
    closure = np.maximum(.75,push-dot(p[:,4:7],n))
    dt = np.clip((dot(gap,n)-.022)*60./closure,-1.7,1.7)
    p,n,gap,push = pose(dt)
    tangent = gap-n*dot(n,gap)
    radius = np.linalg.norm(tangent,axis=1,keepdims=True)
    out = .9*p[:,4:7]+n*(1.84*push-1.77*dot(n,p[:,4:7]))
    vx,vy,vz = np.split(out,3,axis=1)
    x = p[:,1:2]
    y = p[:,2:3]
    net = np.clip(-y/np.maximum(vy,1.),.03,.65)
    clear = p[:,3:4]+net*vz-9.81*(-np.log1p(-.54*net)/.54-net)/.54
    end = held[index,None]-t-dt
    errors = np.column_stack((tangent/.055, np.maximum(radius-.057,0.)/.008,
                          (vx+2.5*x)/1.15,(vy-5.10)/.84,(vz-.49)/.48,
                          np.maximum(abs(x+.36*vx)-.54,0.)/.094,
                          np.minimum(0.,clear-1.047)/.041,
                          np.minimum(end-5.4,0.)/.50))
    facts = np.column_stack((radius,out,clear,end))
    return tuple(a.reshape(len(achieved),achieved.shape[1],-1) for a in (errors,facts))


def update(values,x,offset,damping):
    """Regularized least squares of observed changes under paired movements."""
    response = (values[:,1:12]-values[:,12:])/(2.*RADIUS)
    measured = (response[:,:,None,:]*x[:,None,:,None]).transpose(0,3,2,1)
    system = measured.reshape(-1,offset.size)
    error = values[:,0].ravel()
    prior = np.full_like(offset,2.)
    prior[0] = .7
    lhs = system.T@system+np.diag(prior.ravel()+damping)
    rhs = -system.T@error-(prior*offset).ravel()
    step = np.linalg.solve(lhs,rhs).reshape(offset.shape)
    size = max(1.,np.max(abs(x@step)))
    return offset+.80*step/size


def run():
    files = {Path(__file__),Path(old.shadow.__file__),Path(offset.__file__),ROOT/"MOTOR.md"}
    source = checked(TRAIN,files)
    rows = [r for r in source["rows"] if prior.feature(r) is not None]
    imitation = checked(prior.OUT,files)
    checked(offset.OUT,files)
    body,shift,_ = offset.prior.rate.pilot.teach.sample.high.load(files)
    base = np.array(imitation["weights"])
    shifts = np.zeros_like(base)
    x = np.array([prior.feature(r) for r in rows])
    probes = np.vstack([np.zeros((1,len(UNITS))),np.eye(len(UNITS)),-np.eye(len(UNITS))])*RADIUS
    paths,held = prepared(rows)
    oldwins = np.array([r["base"]["win"] for r in rows])
    evidence,series = [],[]
    best_loss = float("inf")
    best = shifts
    damping = 5.
    with match.native(files) as court:
        files.add(Path(court.job.fork.engine.native.advance.__file__))
        for k in range(STEPS+1):
            weights = base+shifts*UNITS
            codes = (x@weights)[:,None]+probes*UNITS
            observed = np.stack([motor(court,r,z) for r,z in zip(rows,codes,strict=True)])
            values,facts = feedback(observed,paths,held,body,shift)
            main = observed[:,0,11].astype(bool)
            loss = float((values[:,0]**2).sum()+2.*(shifts**2).sum())
            series.append(weights)
            evidence.append(dict(weights=weights.tolist(),loss=loss,damping=damping,
               contacts=facts[:,0].tolist(),legal=main.tolist(),observed=observed.tolist()))
            print(k,round(loss,2),main.sum(),(oldwins&~main).sum(),np.round(facts[:,0].mean(0),3),
                  round(process_time(),1),flush=True)
            if loss<best_loss:
                best_loss,best,best_values = loss,shifts,values
                damping = max(1.,damping*.70)
            else:
                damping *= 4.
            shifts = update(best_values,x,best,damping)
        checks = []
        for r,v in zip(rows,x,strict=True):
            z = skill.decode(r["f"],v@np.array(series))
            tapes = np.stack([skill.motion.drive(b,r["ref"],r["tape"][0],r["limits"]) for b in z])
            checks.append(np.stack([old.perturb(court,fit.state(r),tapes,name)[:,1]
                          for name in old.SHIFTS],axis=1))
    score = np.stack(checks,axis=1)
    assert score[:,:,0].tolist() == [r["legal"] for r in evidence]
    lost = (oldwins&~score[:,:,0]).sum(1)
    stable = score.all(2).sum(1)
    total = score.sum((1,2))
    nominal = score[:,:,0].sum(1)
    margin = [np.mean(np.array(r["contacts"])[:,0]) for r in evidence]
    i = np.lexsort((np.arange(len(series)),margin,-nominal,-total,-stable,lost))[0]
    print("selected",i,nominal,stable,total,lost,round(process_time(),1),flush=True)
    save(OUT,files,index=[r["index"] for r in rows], held=oldwins.tolist(),
         evidence=evidence,score=score.tolist(),selected=int(i))
    if not lost[i] and nominal[i]>oldwins.sum():
        save(skill.MODEL,{OUT},weights=series[i].tolist())


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()
