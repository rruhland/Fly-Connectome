"""CL324. Infer coordination from accumulated command and encoder history."""
import numpy as np
from . import drive_observer as sensor,continual_arrival as prior

ROLES = ('carry','frozen','first','diagonal','reverse','raw','simple','last','supplied')
EYE = np.eye(5)
WINDOW = 12


def basis(x):
    # Estimate lagged reference from a local history of measured motion.
    v = np.diff(x,axis=-2,prepend=x[...,:1,:])/.04
    old = np.concatenate((v[...,:1,:],v[...,:-1,:]),axis=-2)
    return np.concatenate((v,old,np.tanh(v),np.tanh(old),v*abs(v),v-old),axis=-1)


def fit(q,ref):
    x = sensor.encoder(q)
    a = basis(x)[:,2:].reshape(-1,30)
    b = (ref-x)[:,2:].reshape(-1,5)
    return np.linalg.solve(a.T@a+np.eye(30),a.T@b)


def target(player,arm,h,sign):
    f,_ = prior.table.forecast(player,h)
    return prior.request(player,arm,h,f,f,np.zeros(2),'reset',sign)


class Map:
    def __init__(self,role,lag):
        self.role = role
        self.lag = lag
        self.n = 0
        self.reset()

    def reset(self):
        self.gram = np.tile(.07*EYE,(5,1,1))
        self.product = .07*EYE

    def read(self):
        if self.role=='diagonal':
            estimate = np.diag([self.product[i,i]/self.gram[i,i,i] for i in range(5)])
        else:
            estimate = np.linalg.solve(self.gram,self.product[...,None])[...,0]
        if self.role=='reverse':
            estimate = 2*EYE-estimate
        # Bound compensation along poorly observed directions.
        a,s,b = np.linalg.svd(estimate)
        return (a*np.clip(s,.75,1.3))@b

    def update(self,observed,ref,issued,limits):
        if self.role in ('frozen','supplied') or (self.n and self.role=='first'):
            return
        if self.role=='last':
            self.reset()
        stride,lo,hi = limits[:,:5]
        x = np.cumsum(issued[:WINDOW]*stride,axis=0)
        q = observed[:WINDOW+1]
        if self.role=='simple':
            guess = q[1:]+2*np.diff(q,axis=0)
        elif self.role=='raw':
            guess = q[1:]
        else:
            guess = q[1:]+basis(q)[1:]@self.lag
        y = guess-ref
        gap = np.minimum(q[1:]-lo,hi-q[1:])
        # Once a stop has been reached, the entire displacement can be censored.
        w = np.minimum.accumulate(np.clip(gap/.08,.01,1.),axis=0)
        w = w/len(x)
        self.gram += np.einsum('ti,tj,tk->ijk',w,x,x)
        self.product += (w*y).T@x
        self.n += 1


def issue(limits,ref,goal,transform):
    stride,lo,hi = limits[:,:5]
    motor = prior.servo.Servo('fixed',limits)
    inverse = np.linalg.inv(transform)
    aim,rate,deadline = goal
    u = np.zeros((46,5))
    for tick in range(min(46,int(np.ceil(deadline+2)))):
        desired = motor.step(None,ref,aim,rate,deadline-tick)[0]
        u[tick] = np.clip(inverse@desired,-.8,.8)
        ref = np.clip(ref+stride*np.clip(transform@u[tick],-.8,.8),lo,hi)
    return u
