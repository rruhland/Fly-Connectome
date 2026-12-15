"""CL202. Learn a signed 3D miss and separate interception from earned credit."""
import numpy as np
from scipy.special import ndtr
from . import gap_forecast as gap, shared_outcomes as reward

RADIUS = .080


def observed(pose,f,tick):
    """Closest distance on the reconstructed final segment after the shot."""
    x,z,seconds,vx,vy,vz = f
    t = (np.arange(pose.shape[1])-tick)/60-seconds
    ball = np.array([x+t*vx,-1.53+t*vy,z+t*vz-4.905*t*t]).T
    diff = ball[None]-pose[...,:3]
    # Interpolate within adjacent measured intervals only.
    a,v = diff[:,:-1],np.diff(diff,axis=1)
    u = np.clip(-(a*v).sum(2)/np.maximum(1.e-12,(v*v).sum(2)),0.,1.)
    r = a+u[...,None]*v
    valid = (np.arange(len(t)-1)>=tick)&(t[:-1]>=-.15)
    cost = np.where(valid[None]&np.isfinite(r).all(-1),(r*r).sum(2),np.inf)
    nearest = r[np.arange(len(pose)),cost.argmin(1)]
    nearest[~np.isfinite(cost.min(1))] = np.nan
    return nearest


def features(f):
    x,side = gap.key(f,None,'both')
    return x,reward.key(f),side


def kernel(x,y):
    return 1+x@y.T+reward.kernel(x,y)


class Player:
    def __init__(self,forecasts,miss,paid,mode):
        self.mode = mode
        self.actions = paid.shape[1]
        self.x = np.array([features(f)[0] for f in forecasts]).reshape(-1,6)
        self.z = np.array([features(f)[1] for f in forecasts]).reshape(-1,6)
        side = np.where(forecasts[:,0]<0,-1.,1.)
        self.offset = miss.copy()
        self.offset[:,:,0] *= side[:,None]
        self.paid = paid.astype(float)
        self.close = np.linalg.norm(miss,axis=2)<RADIUS
        self.valid = np.isfinite(miss).all(2)
        self.maps = {}
        for i in range(self.actions):
            mask = self.valid[:,i]
            x = self.x[mask]
            cache = mask.tobytes()
            if cache not in self.maps:
                self.maps[cache] = np.linalg.inv(kernel(x,x)+.25*np.eye(len(x)))
        self.reset()

    def reset(self):
        self.recent = []
        self.weights = []
        for i in range(self.actions):
            mask = self.valid[:,i]
            inv = self.maps[mask.tobytes()]
            self.weights.append((self.x[mask],inv,inv@self.offset[mask,i]))

    def predict(self,forecasts):
        x,z,_ = map(np.stack,zip(*(features(f) for f in forecasts)))
        w = reward.kernel(z,self.z)
        wins = w@self.paid
        attempts = np.repeat(w.sum(1,keepdims=True),self.actions,axis=1)
        near = w@self.close
        seen = w@self.valid
        reliable = w@(self.close*self.paid)
        for key,i,won,close in self.recent:
            k = reward.kernel(z,key[None])[:,0]
            wins[:,i] += k*won
            attempts[:,i] += k
            if close is not None:
                near[:,i] += k*close
                reliable[:,i] += k*close*won
                seen[:,i] += k
        success = (.5+wins)/(1+attempts)
        conditional = (.5+reliable)/(1+near)
        binary = (.5+near)/(1+seen)
        vectors = np.stack([kernel(x,bank)@beta for bank,_,beta in self.weights],axis=1)
        radius = np.linalg.norm(vectors,axis=2)
        close = ndtr((RADIUS-radius)/.03)
        for i,(bank,_,_) in enumerate(self.weights):
            if not len(bank):
                close[:,i] = .5
        scores = dict(reward=success,binary=binary*conditional,distance=close)
        score = scores.get(self.mode,close*conditional)
        return reward.choose(score),radius,close,binary

    def update(self,f,i,won,error):
        if self.mode in ('frozen','reward','binary','distance'):
            return
        if (self.mode=='wins' and not won) or (self.mode=='faults' and won):
            return
        x,z,side = features(f)
        valid = np.isfinite(error).all()
        self.recent.append((z,i,won,np.linalg.norm(error)<RADIUS if valid else None))
        if not valid:
            return
        bank,inv,beta = self.weights[i]
        k = kernel(bank,x[None])[:,0]
        v = inv@k
        u = np.r_[-v,1.]
        den = .25+kernel(x[None],x[None])[0,0]-k@v
        residual = error*[side,1,1]-k@beta
        self.weights[i] = (np.vstack((bank,x)),np.pad(inv,((0,1),(0,1)))+np.outer(u,u)/den,
                           np.vstack((beta,np.zeros(3)))+np.outer(u,residual)/den)
