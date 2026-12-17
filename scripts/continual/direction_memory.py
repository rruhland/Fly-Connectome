"""CL394. Learn only the action direction exercised in a short natural movement."""
import numpy as np
from . import forward_coordination as model

CUT = 6
ROLES = ('empty','current','carry','prior','recent','omit','wins','faults','reverse','polar','simple','exact')
I = np.eye(5)


def sense(body,limits,initial,issued,q,simple=False):
    if issued.shape!=(CUT,5) or q.shape!=(CUT+1,5):
        raise ValueError('Expected six commands and seven readings')
    stride,lo,hi = limits[:,:5]
    step = .12
    offsets = np.vstack([np.zeros(5),step*I,-step*I])
    # Differences in predictions under offsets to past inputs only.
    paths = [np.tile(initial,(len(offsets),1))]
    for u in issued:
        paths.append(np.clip(paths[-1]+stride*np.clip(u+offsets,-.8,.8),lo,hi))
    forecast = model.forecast(body,q,np.stack(paths,axis=1),'simple' if simple else 'learned')
    basis = (forecast[1:6]-forecast[6:])/(2*step)
    residual = q[2:].ravel()-forecast[0]
    value = np.linalg.solve(basis@basis.T+(.012/.12)**2*I,basis@residual)
    return issued.mean(0),value


class Store:
    def __init__(self):
        self.gram = .10*I
        self.values = np.zeros_like(I)
        self.latest = None
        self.n = 0

    def read(self,lesson=None,role='carry'):
        gram,values = self.gram,self.values
        if role in ('empty','current','recent'):
            gram,values = .10*I,np.zeros_like(I)
        if self.latest is not None and role in ('recent','omit'):
            x,y = self.latest
            sign = 1. if role=='recent' else -1.
            gram = gram+sign*np.outer(x,x)
            values = values+sign*np.outer(x,y)
        if lesson is not None and role not in ('prior','empty'):
            x,y = lesson
            gram = gram+np.outer(x,x)
            values = values+np.outer(x,y)
        a = I+(-1 if role=='reverse' else 1)*np.linalg.solve(gram,values).T
        u,s,v = np.linalg.svd(a)
        return u@v if role=='polar' else (u*np.clip(s,.75,1.3))@v

    def write(self,lesson):
        x,y = lesson
        self.gram += np.outer(x,x)
        self.values += np.outer(x,y)
        self.latest = lesson
        self.n += 1


def revise(limits,initial,goal,prefix,mapping):
    aim,rate,deadline = goal
    stride,lo,hi = limits[:,:5]
    servo = model.prior.servo.Servo('fixed',limits)
    inverse = np.linalg.inv(mapping)
    ref = initial.copy()
    commands = np.zeros((46,5))
    assert len(prefix)==CUT and CUT<deadline
    for tick in range(min(46,int(np.ceil(deadline+2)))):
        if tick<CUT:
            u = prefix[tick]
        else:
            desired = servo.step(None,ref,aim,rate,deadline-tick)[0]
            u = np.clip(inverse@desired,-.8,.8)
        commands[tick] = u
        ref = np.clip(ref+stride*np.clip(mapping@u,-.8,.8),lo,hi)
    return commands
