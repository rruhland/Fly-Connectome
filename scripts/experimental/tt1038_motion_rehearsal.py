"""Training-only counterfactual practice anchored to the measured encoder trajectory."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import tt1037_practice_cuts as P, tt1036_bounded_teacher as A
from .tt4_transfer_trial import _read, _write, _hash

T, H, K = P.T, P.H, A.K
ROOT = Path('artifacts/tt1038_motion_rehearsal')
PLAN = ROOT/'protocol.json'
ROWS = ROOT/'practice.json.gz'
DEPTH, WIDTH = 4, 96


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    assert _read(P.ROOT/'summary.json')['advance']
    files = [Path(__file__),Path(A.__file__),Path(P.__file__),Path(T.__file__),
             Path(K.__file__),Path(K.H.__file__),Path(K.O.__file__),K.O.MAP,K.S.MODEL,
             P.OBS,P.REF,P.PLAN,P.ROOT/'summary.json',A.PLAN,A.ROOT/'summary.json']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        seed=10381212,
        method='Training on 17 other TT957 unusual failures, identified in hindsight. '
        'Rehearse a changed movement internally from onset using the learned TT689 motor '
        'and TT395 optical map, with additive residuals from a measured encoder trace '
        'on each transition. Use the error in estimated contact and exit on a failed '
        'stroke to anchor a distribution of counterfactual strokes. Four rounds of '
        '96 smooth proposals each, ranked without physical trials. Check the leading '
        'one in TT951 and repeat from the best measured anchor after a failure. '
        'Cap at four physical trials per launch. Perturb successful movements as TT1036. '
        'Also test the first proposal with the same draws ignoring encoder residuals. '
        'No live use of native measurements, future observations, or alternative actions.',
        gate='Continue on a disjoint roster if at least 12/17 recovered and 10 robust '
        'to six or more of eight perturbations. Separately report contact and misses, '
        'first-try improvement against uncorrected body, and every physical trial.'))


def measure(sim,args,d):
    """The extra columns are part of the practice referee, never given to a player."""
    trace = np.full((1,120,17),np.nan)
    call = sim.trajectories
    def wrapper(*args,**kwargs):
        return call(*args,traces=trace,**kwargs)
    with patch.object(sim,'trajectories',wrapper):
        r = T.measure(sim,args,d[None])
    return dict({k:v[0] for k,v in r.items()},trace=trace[0,:32],drive=d)


def incoming(row,cut,x):
    a = row['approach']
    tick = a[0]*60.
    pos = a[1:4]
    # On a second bounce or a fault before approach use the last observed post-bounce path.
    usable = tick>8-cut
    if not usable:
        tick = np.clip(8.-cut+60.*(-1.5-x[1])/x[4],4.,28.)
        dt = (tick+cut-8.)/60.
        pos = x[:3]+dt*x[3:]-[0.,0.,4.905*dt**2]
    dt = (tick+cut-8.)/60.
    v = x[3:]*(1.-.13*abs(x[4])*dt)-[0.,0.,9.81*dt]
    i = int(np.clip(np.floor(tick)-1,0,29))
    if usable and np.isfinite(row['trace'][i,0]):
        v = row['trace'][i,3:6]-[0.,0.,9.81*(tick-i)/60.]
    start = int(np.clip(np.round(tick)-5,0,21))
    delta = ((np.arange(start,start+11)-tick)/60.)[:,None]
    ball = pos+v*delta-[0.,0.,4.905]*np.square(delta)
    return tick,start,ball,v,usable


def path(model,args,row,drives,n,adjust):
    motor,mapper,_ = model
    gain,q,prev,ref,stride = args
    initial = A.Body.body(q,prev,ref)
    s = np.repeat(initial[None],len(drives),axis=0)
    states = [s[:,:5]]
    recorded = row['trace']
    for i in range(n):
        u = stride[:5]*np.clip(drives[:,i]-s@gain.T,-.8,.8)
        s = K.H.step(s,u,motor)
        # Sample zero is the previously tried movement. Match its measured
        # joint increments exactly, applying the same local error to its neighbors.
        if adjust and np.isfinite(recorded[i+1,6]):
            target = recorded[i+1,6:11]
            step = target-recorded[i,6:11]
            actual = np.r_[target,step,recorded[i,11:16]-target]
            s += actual-s[0]
        states.append(s[:,:5])
    return np.stack(states,axis=1)


def predict(model,args,row,drives,context,adjust):
    tick,start,ball,v,usable = context
    joints = path(model,args,row,drives,start+10,adjust)
    pose = model[1].predict(joints[:,start:].reshape(-1,5)).reshape(len(drives),11,6)
    pose[:,:,3:] *= np.sign(pose[:,:,4:5])
    a,feedback = row['approach'],row['exit']
    if usable:
        j = int(np.clip(np.floor(tick)-start,0,9))
        s = tick-start-j
        ref = pose[0,j]*(1.-s)+pose[0,j+1]*s
        true = np.r_[a[4:7],a[7:10]*np.sign(a[8])]
        pose += true-ref
        pose[:,:,3:] /= np.maximum(1.e-6,np.linalg.norm(pose[:,:,3:],axis=2,keepdims=True))
    rel = ball-pose[:,:,:3]
    gap = np.sum(rel*pose[:,:,3:],axis=2)-.019
    passed = gap<=0.
    j = np.where(passed.any(1),np.argmax(passed,axis=1),np.argmin(abs(gap),axis=1)).clip(1,10)
    idx = np.arange(len(drives))
    f = np.clip(gap[idx,j-1]/np.maximum(1.e-5,gap[idx,j-1]-gap[idx,j]),0.,1.)[:,None]
    def point(a):
        return (1.-f)*a[idx,j-1]+f*a[idx,j]
    p = point(pose)
    n = p[:,3:]
    n /= np.maximum(1.e-5,np.linalg.norm(n,axis=1,keepdims=True))
    delta = point(rel)
    off = delta-n*np.sum(n*delta,axis=1,keepdims=True)
    dt = (j[:,None]-1.+f+start-tick)/60.
    vel = v-[0.,0.,9.81]*dt
    motion = 60.*(pose[idx,j]-pose[idx,j-1])
    closing = np.sum((motion[:,:3]-vel)*n-motion[:,3:]*delta,axis=1,keepdims=True)
    outgoing = vel+1.84*n*closing
    if feedback[1] and feedback[-1]<.075 and np.linalg.norm(off[0])<.078:
        outgoing += np.clip(feedback[2:5]-outgoing[0],-1.6,1.6)
    else:
        outgoing -= .12*n
    pos = p[:,:3]+delta+[.0,.025,.02]
    gap_error = np.sum(delta*n,axis=1)-.019
    return off,outgoing,pos,gap_error


def objective(results):
    off,velocity,pos,gap = results
    vx,vy,vz = velocity.T
    h = np.sqrt(np.maximum(.02,vz**2+19.62*(pos[:,2]-.78)))
    t = (vz+h)/9.81
    xy = pos[:,:2]+velocity[:,:2]*(t/(1.+.08*np.maximum(0.,vy)*t))[:,None]
    xy[:,1] -= .08*(vz-3.)
    dist = np.linalg.norm(off,axis=1)
    rim = np.maximum(0.,dist-.04)/.014
    place = (xy-np.clip(xy,[-.24,.62],[.24,.9]))/[.26,.22]
    cost = (rim**2+(gap/.023)**2+np.square(place).sum(1)
            +.14*np.square((velocity-[0.,4.,2.9])/[1.3,1.2,1.65]).sum(1))
    return cost


def propose(model,args,row,cut,x,seed,adjust):
    rng = np.random.default_rng(seed)
    context = incoming(row,cut,x)
    d = row['drive']
    n = int(np.clip(np.ceil(context[0])+1,4,31))
    shape = np.zeros((32,4))
    shape[:n] = np.cos(np.outer((np.arange(n)+.5)*np.pi/n,np.arange(4)))
    count = 20
    elite = np.zeros((1,count))
    mean,cov = np.zeros(count),.19**2*np.eye(count)
    for generation in range(DEPTH):
        change = rng.normal(size=(WIDTH//2,count))@np.linalg.cholesky(cov).T
        z = np.vstack([np.zeros(count),elite,mean+change,mean-change])
        drives = d+shape@z.reshape(-1,4,5)
        cost = objective(predict(model,args,row,drives,context,adjust))
        order = np.argsort(cost+.18*np.square(z).sum(1))
        elite = z[order[:10]]
        mean = elite.mean(0)
        cov = .36*cov+.64*np.cov(elite.T)+.018**2*np.eye(count)
    return drives[order[0]],float(cost[0]),float(cost[order[0]])


def quality(row):
    feed = row['exit']
    if not feed[1] or feed[-1]>=.0755:
        return 20.+60.*min(.5,feed[0])
    xy = A.landing(feed[5:8],feed[2:5])[0]
    return min(18.,np.linalg.norm(xy-[0.,.75])+20*max(0.,feed[-1]-.06))


def teach(model,sim,args,anchor,cut,x,seed):
    trials = [measure(sim,args,anchor)]
    assert not trials[0]['legal']
    steps = []
    for k in range(4):
        best = int(np.argmin([quality(r) for r in trials]))
        d,original,predicted = propose(model,args,trials[best],cut,x,seed+k,True)
        if not k:
            plain = propose(model,args,trials[0],cut,x,seed,False)[0]
            control = bool(measure(sim,args,plain)['legal'])
        row = measure(sim,args,d)
        trials.append(row)
        steps.append(dict(anchor=best,prior=float(quality(trials[best])),forecast=[original,predicted],
                          touched=bool(row['exit'][1]),legal=bool(row['legal']),score=float(quality(row)),
                          drive=d.tolist()))
        if row['legal']:
            break
    stability = []
    if row['legal']:
        stability = T.measure(sim,args,A.noise(d,np.random.default_rng(seed+9)))['legal'].tolist()
    return dict(touched=bool(trials[0]['exit'][1]),solved=bool(row['legal']),control=control,
                stable=stability,steps=steps)


def report(plan,rows,root,elapsed):
    f = root/'practice.json.gz'
    _write(f,dict(protocol=_hash(plan),rows=rows))
    wins = [r for r in rows if r['solved']]
    robust = [r for r in wins if sum(r['stable'])>=6]
    attempts = sum(len(r['steps']) for r in rows)
    return dict(protocol=_hash(plan),practice=_hash(f),solved=[r['i'] for r in wins],
                robust=[r['i'] for r in robust],touch=sum(r['touched'] for r in rows),
                new_touch=sum(not r['touched'] for r in wins),nominal=sum(r['control'] for r in rows),
                by_attempt=[sum(len(r['steps'])<=i for r in wins) for i in range(1,5)],
                anchors=len(rows),controls=len(rows),attempts=attempts,validation=8*len(wins),
                surrogate_draws=(attempts+len(rows))*DEPTH*WIDTH,cpu=elapsed)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    t = process_time()
    model = A.model()
    a = P.F.referee()
    ref,public = dict(np.load(P.REF)),dict(np.load(P.OBS))
    rows = []
    with H.U.Y.course(a),H.S.C.NEAR.local.partner.enabled([]):
        sim = H.A.L.F.native.Rollout(a,1)
        for i in np.flatnonzero(~ref['legal']).tolist():
            args = P.restore(a,i,0,public,ref)
            launch = int(public['launch'][i])
            z = teach(model,sim,args,ref['prior'][i,:32],0,public['observations'][i,9,:6],p['seed']+10*i)
            rows.append(dict(i=i,launch=launch,**z))
            print(i,launch,z['touched'],z['solved'],len(z['steps']),z['control'],sum(z['stable']),flush=True)
    assert len(rows)==len(set(r['launch'] for r in rows))==17
    s = report(PLAN,rows,ROOT,process_time()-t)
    s['advance'] = len(s['solved'])>=12 and len(s['robust'])>=10
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for option in sys.argv[1:]:
        globals()[option]()
