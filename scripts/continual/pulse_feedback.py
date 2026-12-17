"""CL416. Recover an inverse readout by regressing with a learned impulse response."""
import numpy as np
from . import drive_observer as sensor

K = 9
H = 46
PERIOD = sensor.UNIT
EMPTY = np.eye(K)[0]
ROLES = ('sustain','scatter','reach','cold','broken','early','fixed','lag')


def issue(command,ref,limits):
    stride,lo,hi = limits[:,:5]
    lower = np.ceil(np.maximum(lo,ref-.8*stride)/PERIOD)
    upper = np.floor(np.minimum(hi,ref+.8*stride)/PERIOD)
    dest = PERIOD*np.clip(np.rint((ref+command*stride)/PERIOD),lower,upper)
    return (dest-ref)/stride,dest


def activities(seed,ref,limits,goal,t):
    rng = np.random.default_rng([416,seed])
    stride,lo,hi = limits[:,:5]
    z = rng.choice([-1.,1.],(3,5))
    z[:,ref-lo<.10] = 1.
    z[:,hi-ref<.10] = -1.
    sustained = np.repeat(np.stack((z,-z),axis=1).reshape(-1,5),3,axis=0)
    scattered = np.stack([rng.permutation(v) for v in sustained.T],axis=1)
    reach = np.tile((goal-ref)/(stride*t),(18,1))
    return np.stack([sustained*.36,scattered*.36,reach])


def quantize(ref,limits,u):
    out = []
    for row in u:
        sent,ref = issue(row,ref,limits)
        out.append(sent)
    return np.stack(out)


def history(u):
    return np.stack([np.pad(u,((j,0),(0,0)))[:len(u)] for j in range(K)],axis=-1)


class Experience:
    def __init__(self):
        self.gram = .025*np.eye(K)
        self.cross = .025*EMPTY.copy()

    def update(self,x,y):
        self.gram += x.T@x
        self.cross += x.T@y

    def filter(self):
        # Joint references settle to their commanded position at rest.
        g,v = np.linalg.solve(self.gram,np.stack((self.cross,np.ones(K)),axis=1)).T
        return g+v*((1.-g.sum())/v.sum())


def fit(q,u,stride):
    model = Experience()
    model.update(history(u).reshape(-1,K),(np.diff(q,axis=0)/stride).ravel())
    return model.filter()


def readout(g):
    # F[d] is displacement after d cycles from one unit reference increment.
    # Estimate the first-action regression from covariances, without rollouts.
    f = np.r_[0.,np.cumsum(g),np.ones(H+K)]
    v = np.r_[0.,g,np.zeros(H+K)]
    lag = np.arange(1,K+1)
    coef = []
    for h in range(1,H+1):
        offsets = np.arange(h,0,-1)
        z = np.stack((f[offsets],v[offsets]))
        c = .9**np.abs(np.subtract.outer(offsets,offsets))
        x = z@c
        a = np.linalg.solve(x@z.T+np.diag([.002,.002]),x[:,0])
        past = np.stack((1.-f[h+lag],-v[h+lag]))
        coef.append(np.r_[a,a@past])
    return np.stack(coef)


def train(q,u,stride):
    main = fit(q[0],u[0],stride)
    return dict(sustain=main,scatter=fit(q[1],u[1],stride),reach=fit(q[2],u[2],stride),
                cold=EMPTY,broken=fit(q[0],np.roll(u[0],7,axis=0),stride),
                early=fit(q[0,:7],u[0,:6],stride),fixed=2.,lag=float(np.clip(main@np.arange(K),0.,6.)))


def weights(filters):
    return {k:readout(g) if np.ndim(g) else float(g) for k,g in filters.items()}


def direct(w,gap,velocity,h,prior):
    if np.ndim(w)==0:
        left = h-w
        return velocity+(gap-left*velocity)*(2./max(2.,left+1.))
    t = min(float(H),max(1.,h))
    j = int(t)-1
    a = w[j]+(t-j-1)*(w[min(j+1,H-1)]-w[j])
    return a[0]*(gap+(t-h)*velocity)+a[1]*velocity+a[2:]@prior


def motion(w,ref,limits,goal,speed,clock):
    stride = limits[0,:5]
    prior = np.zeros((K,5))
    u = np.zeros((H,5))
    for i in range(H):
        if clock-i<=-2.:
            break
        cmd = direct(w,(goal-ref)/stride,speed/stride,clock-i,prior)
        u[i],ref = issue(cmd,ref,limits)
        prior[1:] = prior[:-1]
        prior[0] = u[i]
    return u
