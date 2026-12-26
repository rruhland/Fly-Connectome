"""CL1634. A public-input, offline teacher of smooth changes after four writes."""
from itertools import product
import numpy as np

from . import intercept_memory as motor
from .free_intercept import ramp, target

# First face uses the same sign as the CL907 demonstration generator.
SETTINGS = np.array(list(product((-1.,1.),(-.48,0.,.48),(-.24,0.,.24),
                                 (0.,1.),(-.75,.75))))
STARTS = 4
HORIZON = 72
PREFIX = 4
THRESHOLD = .055


def prior(bank, f, ref, limits, arm, shift):
    ids,w = motor.address(bank[0],f)
    code = w @ bank[1][ids]
    pose = arm.pose(ref+code[:5])[0]
    z = np.zeros((1,12))
    z[0,10] = code[10]/6.
    ball = target(f,z)[0][0]
    gap = ball-pose[:3]-shift
    radius = np.linalg.norm(gap-(gap @ pose[3:])*pose[3:])
    old = motor.decode(code,60*f[2],ref,limits)
    return code,float(radius),np.pad(old,((0,HORIZON-len(old)),(0,0)))


def join(prefix, ref, limits):
    step,lo,hi = limits[:,:5]
    q = ref.copy()
    for u in prefix:
        q = np.clip(q+step*u,lo,hi)
    return q,step*prefix[-1]


def decode(codes, clock, prefix, ref, limits):
    """Approach, drive and braking rates integrated across four-tick blends."""
    assert prefix.shape==(PREFIX,5)
    stride,lo,hi = limits[:,:5]
    cap = .8*stride
    q,s = join(prefix,ref,limits)
    codes = np.atleast_2d(codes)
    t = np.clip(clock+codes[:,10:11],15.,HORIZON-5.)
    v = np.clip(codes[:,5:10],-cap,cap)
    u = np.clip((ref+codes[:,:5]-q-2*s-4*v)/(t-10),-cap,cap)
    k = np.arange(PREFIX,HORIZON+1)[None,:]
    blend = ramp(k-PREFIX,4.)
    drive = ramp(k-t+6.,4.)
    release = ramp(k-t-1.,4.)
    path = (q+(k-PREFIX-blend)[:,:,None]*s
            +(blend-drive)[:,:,None]*u[:,None]+(drive-release)[:,:,None]*v[:,None])
    rates = np.diff(np.clip(path,lo,hi),axis=1)/stride
    first = np.broadcast_to(prefix,(len(codes),PREFIX,5))
    return np.concatenate((first,np.clip(rates,-.8,.8)),axis=1)


def fit(f, ref, limits, arm, shift, prefix, old_code):
    """Optimize approximate meeting and drive. Neither native score nor rollout is available."""
    settings = np.repeat(SETTINGS,STARTS,axis=0)
    stride,lo,hi = limits[:,:5]
    cap = .8*stride
    clock = 60*f[2]
    q4,s = join(prefix,ref,limits)
    base = q4+2*s
    # One row of twelve parameters per start. The last two change time and duration.
    def endpoint(z):
        v = cap*z[:,5:10]
        t = clock+11*z[:,10:11]
        a = (t-10)*cap*z[:,:5]
        return base+a+4*v, v, a

    def errors(z):
        count = len(z)//len(settings)
        face,dx,dy,lag,_ = np.split(np.repeat(settings,count,axis=0),5,axis=1)
        aim = z.copy()
        aim[:,10] *= 11/6.
        ball,vin,vout = target(f,aim)
        travel = -np.expm1(-.54*(.69+.19*z[:,11:12]))/.54
        vout[:,:2] += np.hstack((dx,dy))/travel
        goal,v,a = endpoint(z)
        reached = goal-lag*v
        y,y1 = np.split(arm.pose(np.vstack((reached,reached+.01*v))),2)
        d = 6000*(y1-y)
        n = face*y[:,3:]
        gap = ball-y[:,:3]-shift
        depth = (gap*n).sum(1,keepdims=True)
        tangent = gap-depth*n
        speed = (n*d[:,:3]-gap*face*d[:,3:]).sum(1,keepdims=True)
        out = .9*vin+n*(1.89*speed-1.79*(vin*n).sum(1,keepdims=True))
        # Soft limit penalty at the start and end of the striking phase.
        poses = np.hstack((base+a-2*cap*z[:,:5],goal+v))
        excess = poses-np.clip(poses,np.tile(lo,2),np.tile(hi,2))
        return np.column_stack(((depth-.026)/.003,tangent/.022,(out-vout)/.4,
            excess/.005,np.minimum(n[:,1]-.28,0.)/.08,.18*z,.35*(v-s)/cap,
            .25*(z[:,:5]-s/cap),.35*(z[:,5:10]-z[:,:5])))

    count = len(settings)
    z = np.random.default_rng(1634).uniform(-.45,.45,(count,12))
    z[:,11] = settings[:,4]
    z[:,10] = np.tile([old_code[10]/11.,-.65,.4,-.2],len(SETTINGS))
    z[::STARTS,5:10] = old_code[5:10]/cap
    q = ref+old_code[:5]+z[:,:5]
    q[::STARTS] = ref+old_code[:5]
    q[:,4] += np.where(settings[:,0]>0,np.where(q[:,4]>ref[4],-np.pi,np.pi),0.)
    z[:,:5] = (q-base-4*cap*z[:,5:10])/((clock+11*z[:,10:11]-10)*cap)
    lower = -np.ones(12)
    lower[10] = max(-1.,(15-clock)/11.)
    z = np.clip(z,lower,1.)
    damping = np.full((count,1,1),2.)
    eye = np.eye(12)
    for _ in range(24):
        e = errors(z)
        tests = (z[:,None]+.0001*eye).reshape(-1,12)
        jac = (errors(tests).reshape(count,12,-1)-e[:,None])/.0001
        step = np.linalg.solve(jac@jac.transpose(0,2,1)+damping*eye, jac@e[:,:,None])
        next_z = np.clip(z-step[:,:,0],lower,1.)
        better = (errors(next_z)**2).sum(1)<(e**2).sum(1)
        z[better] = next_z[better]
        damping = np.clip(damping*np.where(better,.45,5.)[:,None,None],.001,1.e7)
    raw = errors(z)
    cost = np.sum(raw**2,axis=1)
    choice = np.argmin(cost.reshape(-1,STARTS),axis=1)+STARTS*np.arange(len(SETTINGS))
    z = z[choice]
    goal,v,_ = endpoint(z)
    codes = np.column_stack((goal-ref,v,11*z[:,10]))
    score = cost[choice]+.2*np.sum((SETTINGS[:,1:3]/[.48,.24])**2,axis=1)
    radius = .022*np.linalg.norm(raw[choice,1:4],axis=1)
    return codes,score,radius
