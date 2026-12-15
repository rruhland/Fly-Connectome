"""CL262. Estimate a persistent bounce change from earlier optical measurements."""
import numpy as np
from . import range_control as control,table_surface as prior
from .table_surface import motor

SCALE = np.array([.04,.012,.20,.25])
INDEX = np.array([1,2,4,5])


def effects(x,f):
    _,bounce = motor.cam.flight(x)
    vertical = prior.sensitivity(x,f)
    post = max(0.,f[2]-bounce) if bounce else 0.
    delay = np.array([0.,f[5]*post,post,0.,-f[4],-9.81*post])
    return np.column_stack((vertical,delay))


class Memory:
    def __init__(self):
        self.precision = np.eye(2)*100.
        self.total = np.zeros(2)
        self.n = 0

    def read(self):
        cov = np.linalg.inv(self.precision)
        mean = cov@self.total
        sd = np.sqrt(np.diag(cov))
        return mean,bool(mean[0]<-sd[0] and mean[1]>sd[1])

    def write(self,design,error):
        x = design[INDEX]/SCALE[:,None]
        y = error[INDEX]/SCALE
        self.precision += x.T@x
        self.total += x.T@y
        self.n += 1


def forecast(player,h):
    base = player.observer.predict(*motor.cam.features(h['x']))
    return base,effects(h['x'],base)


def action(player,arm,h,f,active,mode='coupled',lock=None):
    bank = player.params
    initial = np.r_[h['q'][:5],h['ref'][:5]]
    if lock is None:
        j,goal,clock = motor.path.retrieve(bank,f,initial,'metric')
    else:
        j = lock
        e,_,t = motor.path.differences(bank,f)
        delta = np.clip(bank['readout'][j]@e[j],-1.5*motor.path.SCALES,1.5*motor.path.SCALES)
        goal,clock = bank['goal'][j]+delta[:5],60*(t[j]+delta[5])
    velocity = bank['rate'][j]
    if active:
        pose,rate = control.adjustment(bank,j,f,arm)
        velocity = np.clip(velocity+rate,-.069,.069)
        if mode=='coupled':
            goal = goal+pose[:5]
            clock += 60*pose[5]
    return motor.path.motion(goal,velocity,clock,initial[5:],bank['limits'],46),j
