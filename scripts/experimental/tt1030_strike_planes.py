"""Control a full feedback drive by its target paddle pose and speed at a chosen plane."""
from pathlib import Path
from time import process_time
from types import SimpleNamespace
import sys

import numpy as np
from scipy.stats import qmc
import mujoco

from . import tt1005_stroke_observations as R, tt1000_velocity_practice as B
from . import tt653_body_feedback as Body, tt830_low_sighting as Flight
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1030_strike_planes')
PLAN = ROOT/'protocol.json'
K = B.K
N = 24
PLANES = (-1.42,-1.53,-1.63)
SEED = 1030121226
GROUPS = ('fast','low','high','wide','other')


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(B.__file__),Path(K.__file__),Path(Body.__file__),
             Path(Flight.__file__),Path(R.__file__),R.PLAN,R.ROOT/'summary.json',R.TEST,R.FIXTURE,
             B.PLAN,B.V.P.RESPONSE,K.O.MAP,K.S.MODEL,Path(B.C.__file__),B.C.L.F.CPP]
    assert _read(R.ROOT/'summary.json')['agreement']==52
    pins = {str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}
    _write(PLAN,dict(pins=pins,planes=PLANES,seed=SEED,groups=GROUPS,
        method='All 53 historical TT969 unfamiliar +6 approaches in TT1005 for training. '
        'From the public cue and current encoders read the TT934 ordinary trajectory, '
        'predict a closed-loop arm response and apply an analytic weighted inverse '
        'to 24 feedback drives. Desired contact at one of three fixed planes, '
        'with an impact normal, outgoing speed and displacement on the face. '
        'Screen 32 common target perturbations per plane. Group by estimated '
        'time <=8.5 ticks, remaining low z<1.015, long time >14, wide x beyond '
        '30 cm, then other. Include every eligible win and fault. Score one shared '
        'change per group against the recorded movement in TT951 practice only. '
        'TT994 excluded. No claims from selecting alternatives on training cases.',
        gate='Require >=51 agreements, >=11/23 native faults accessible in aggregate, '
        'and >=5 net training gains with <=3 spoiled native successes by shared '
        'targets. Otherwise abandon this target allocation. For promising groups '
        'fit robustness and report held-launch transfer separately.'))


def family(k):
    t,x,z = k[:3]
    return 0 if t<=8.5 else 1 if z<1.015 else 2 if t>14. else 3 if abs(x)>.30 else 4


def dynamics(m):
    with np.load(B.V.P.RESPONSE) as f:
        a,b = Body.dynamics(f['w'])
    return a,b,m.actor.gain,m.limits


def forecast(m,h,cal):
    # One unmodified optical program supplies both the prior and the linearization.
    a,b,gain,limits = cal
    q,prev,ref = h[-1,6:12],h[-2,6:12],h[-1,12:]
    key = Flight.view(h[-1,:6])
    m.policy.active = False
    m.policy.read(0,h[0,:6])
    src = m.policy.read(6,h[-1,:6])[0][6:]
    assert src.shape==(14,5)
    # Preserve current preparation on long flights by translating the command clock.
    lag = np.clip(key[0]-11.,0.,9.)
    d = np.stack([np.interp(np.arange(N)-lag,np.arange(14),v) for v in src.T],axis=1)
    stride,lo,hi = [v[:5] for v in limits]
    s = Body.body(q,prev,ref)[None]
    e = np.eye(5*N)
    derivative = np.zeros((15,5*N))
    path, op = [s[0,:5]], [derivative[:5]]
    for i,drive in enumerate(d):
        raw = drive-s[0]@gain.T
        r = s[0,:5]+s[0,10:]
        intended = r+stride*np.clip(raw,-.8,.8)
        dr = np.clip(intended,lo,hi)-r
        s = K.H.step(s,dr[None],m.motor)
        # A measured first-order impulse with rate and position rail attenuation.
        enabled = np.clip((1.12-abs(raw))/.48,.10,1.)
        room = np.clip((np.minimum(hi-intended,intended-lo)+.035)/.055,.08,1.)
        du = (e[5*i:5*i+5]-gain@derivative)*(enabled*stride)[:,None]
        dr_op = room[:,None]*du-(1.-room[:,None])*(derivative[:5]+derivative[10:])
        derivative = a@derivative+b@dr_op
        op.append(derivative[:5])
        path.append(s[0,:5])
    path = np.asarray(path)
    eps = np.eye(5)*.001
    points = np.concatenate([path[:,None],path[:,None]+eps,path[:,None]-eps],axis=1)
    poses = m.mapper.predict(points.reshape(-1,5)).reshape(len(path),11,6)
    poses[:,:,3:] *= np.sign(poses[:,:,4:5])
    jac = (poses[:,1:6]-poses[:,6:]).transpose(0,2,1)/.002
    return key,d,poses[:,0],jac@op


def operator(program,plane):
    key,d,poses,op = program
    # Plane time and rebound-aware ball state. Account for mild horizontal drag.
    t,x,z,vx,vy,vz = key
    dt = (plane+1.53)/vy+.5*.13*(t/60.)**2*abs(vy)
    tick = np.clip(t+60*dt,1.,N-1.)
    pos = np.array([x+dt*vx,plane,z+dt*vz-4.905*dt*dt])
    vin = np.array([vx,vy,vz-9.81*dt])
    out = np.array([-.85*pos[0],4.12,2.92-1.7*(pos[2]-1.06)])
    diff = out-vin
    n = diff/np.linalg.norm(diff)
    closing = np.linalg.norm(diff)/1.80 + n@vin
    e1 = np.cross(n,[0.,0.,1.])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(e1,n)
    frame = np.vstack([e1,e2,n])
    j = int(tick)
    s = tick-j
    def mix(a):
        return (1.-s)*a[j]+s*a[j+1]
    def rate(a):
        return 60.*((1.-s)*(a[j+1]-a[j-1])*.5+s*(a[j+1]-a[j]))
    base = mix(poses)
    J,Jv = mix(op),rate(op)
    relative = pos-base[:3]
    target = np.r_[frame@relative-[0.,0.,.024], -frame[:2]@base[3:],
                   closing-n@rate(poses)[:3]+relative@rate(poses)[3:]]
    A = np.vstack([frame@J[:3],frame[:2]@J[3:],
                   n@Jv[:3]-relative@Jv[3:]+rate(poses)[3:]@J[:3]])
    # The goal coordinates are two on-face offsets, normal travel, yaw, pitch and speed.
    tol = np.array([.022,.022,.036,.068,.072,.38])
    A = A/tol[:,None]
    perturb = np.array([.046,.045,.05,.105,.14,.74])
    rhs = np.c_[target, np.diag(perturb)]/tol[:,None]
    # Smooth effort penalty. Solve in the smaller six-dimensional task space.
    A = A.reshape(6,N,5)
    smooth = .6*A.copy()
    smooth[:,1:] += .2*A[:,:-1]
    smooth[:,:-1] += .2*A[:,1:]
    smooth[:,j+1:] = 0.
    smooth = smooth.reshape(6,-1)
    delta = smooth.T@np.linalg.solve(A.reshape(6,-1)@smooth.T+.22**2*np.eye(6),rhs)
    return d,delta.reshape(N,5,7),float(tick)


def emit(op,params):
    d,delta,tick = op
    p = np.atleast_2d(params)
    step = np.einsum('ijk,ak->aij',delta,np.c_[np.ones(len(p)),p[:,:6]])
    step *= (1.+.40*p[:,6,None,None])
    result = np.zeros((len(p),32,5))
    result[:,:N] = d+np.clip(step,-.85,.85)
    result[:,N:] = d[-1]
    return result


def proposals():
    z = 2*qmc.Sobol(7,scramble=True,seed=SEED).random_base2(5)-1
    z[0] = 0.
    return z


def world():
    B.C.compiled()
    B.S.C.worker([0])
    a = B.S.M.WORLD[0][0]
    a.max_steps = 1000000
    return a


class Referee:
    def __init__(self,a):
        self.a = a
        self.env = SimpleNamespace(engine=SimpleNamespace(predict=B.C.L.F.native.Rollout(a,1)))
        with np.load(R.TEST) as f:
            self.gain,self.stride = f['gain'],f['stride']
            self.h = f['public']
        with np.load(R.FIXTURE) as f:
            self.states,self.flags,self.prior,self.paid = [f[k] for k in ('opaque','received','prior','legal')]
    def score(self,i,drives):
        a = self.a
        mujoco.mj_setState(a.model,a.data,self.states[i],R.SPEC)
        a._received_bounce = bool(self.flags[i])
        w = self.h[i]
        q,prev,ref = w[-1,6:12],w[-2,6:12],w[-1,12:]
        assert np.array_equal(a.joints,q)
        return B.C.teacher(self.env,drives,(self.gain,q,prev,ref,self.stride))[:2]


def pick(groups,y,paid):
    choices,saved,lost = [],0,0
    for g in range(len(GROUPS)):
        rows = np.array(groups)==g
        gains = y[rows&~paid].sum(0)
        losses = (~y[rows&paid]).sum(0)
        utility = gains-2*losses
        best = int(utility.argmax())
        if utility[best]<2:
            choices.append(None)
            continue
        choices.append(best)
        saved += int(gains[best])
        lost += int(losses[best])
    return dict(choices=choices,saved=saved,lost=lost)


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    t = process_time()
    with np.load(R.TEST) as f:
        samples = f['public']
    m = B.Y.motor('early')
    cal = dynamics(m)
    z = proposals()
    programs = [forecast(m,h,cal) for h in samples]
    drives = [np.concatenate([emit(operator(v,plane),z) for plane in PLANES]) for v in programs]
    groups = [family(v[0]) for v in programs]
    a = world()
    with B.Y.course(a), B.S.C.NEAR.local.partner.enabled([]):
        judge = Referee(a)
        y = []
        for i,block in enumerate(drives):
            ok = judge.score(i,np.concatenate([judge.prior[i,None],block]))[0]
            y.append(ok)
            if i%10==0:
                print(i,round(process_time()-t,1),flush=True)
    y = np.asarray(y)
    paid = judge.paid.astype(bool)
    agreement = int((paid==y[:,0]).sum())
    capacity = int(y[~paid,1:].any(1).sum())
    best = pick(groups,y[:,1:],paid)
    ok = agreement>=51 and capacity>=11 and best['saved']-best['lost']>=5 and best['lost']<=3
    print(agreement,capacity,best,ok)
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),cpu=process_time()-t,
           keys=[v[0].tolist() for v in programs],groups=groups,params=z.tolist(),
           paid=paid.tolist(),legal=y.tolist(),agreement=agreement,
           capacity=capacity,best=best,advance=ok))


if __name__=='__main__':
    globals()[sys.argv[1]]()
