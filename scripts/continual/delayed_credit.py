"""CL230. Shared action values for the current award and one physical successor."""
from copy import deepcopy
import numpy as np
from . import path_condition as path

ROLES = ('first','second','frozen','online','cold','reset','immediate','unrelated','rank','last','wins','faults')


def features(f,meta,commands,params):
    """Both commands are available before executing a movement."""
    width,height,time,vx,vy,vz = f
    key = path.key(np.array([width,path.PLANE,height]),np.array([vx,vy,vz]),time)
    context = np.clip([width/.35,(height-1.)/.3,(-vy-3.)/2,(time-.45)/.25],-1.,1.)
    rows = []
    for j,(r,u) in enumerate(zip(meta[:2],commands[:2],strict=True)):
        i = int(r[0])
        mismatch = min(1.,np.linalg.norm(key-params['key'][i])/4)
        activity = np.mean(abs(u[:10]))/.8
        phase = np.clip(r[1]/.15,-1.,1.)
        delta = np.clip(r[2:]/(1.5*path.POSE_SCALE),-1.,1.)
        stable = float(params['stable'][i])
        rows.append(np.r_[1.,float(j),stable,context,mismatch,activity,phase,delta,
                          context*mismatch,context*phase,context*activity,delta*context[1]])
    return np.stack(rows)


class Estimate:
    def __init__(self):
        self.cov = None
        self.last = np.zeros((2,2))

    def observe(self,x,y):
        if self.cov is None:
            self.cov = np.eye(len(x))
            self.coef = np.zeros((len(x),2))
        weight = self.cov@x
        gain = weight/(1+x@weight)
        self.coef += np.outer(gain,y-x@self.coef)
        self.cov -= np.outer(gain,weight)
        self.last[int(x[1])] = y

    def predict(self,pair):
        return pair@self.coef if self.cov is not None else np.zeros((len(pair),2))


class Player:
    def __init__(self,role,prior):
        assert role in ROLES
        self.role = role
        self.prior = prior
        self.memory = Estimate() if role=='cold' else deepcopy(prior)
        self.previous = None
        self.latest = None

    def boundary(self):
        if self.role=='reset':
            self.memory = deepcopy(self.prior)
        if self.latest is not None:
            self.previous = self.latest
        self.latest = None

    def choose(self,x):
        if self.role in ('first','second'):
            return int(self.role=='second')
        if self.role=='rank':
            x = x[:,:2]
        raw = self.memory.last if self.role=='last' else self.memory.predict(x)
        score = raw[:,0] if self.role=='immediate' else raw.mean(axis=1)
        return int(score[1]>score[0]+.05)

    def write(self,x,y):
        if self.role in ('first','second','frozen'):
            return
        if self.role=='wins' and not y[0] or self.role=='faults' and y[0]:
            return
        if self.role=='unrelated':
            self.latest = y[1]
            y = np.array([y[0],self.previous if self.previous is not None else 0.])
        if self.role=='rank':
            x = x[:2]
        self.memory.observe(x,y)
