"""CL400. Predict the value of an optical innovation during the active movement."""
import numpy as np
from . import fast_consensus as fast
from .fast_consensus import policy

ROLES = ('keep','anchor','replace','half','learn','reverse','last','omit','later')
SCALE = np.array([.08,.065,.05,1.,.95,1.])
cam = policy.table.motor.cam


def packet(obs):
    falling = bounced = False
    for t,(_,x,q,ref) in enumerate(obs):
        if x is None:
            continue
        if x[4]>=-.85 or x[1]<=cam.PLANE:
            break
        falling |= x[5]<-.2
        bounced |= falling and x[5]>.2
        if x[1]<=-.72:
            f = cam.flight(x,bounced)[0]
            f[2] += t/60
            return t,f,np.array(q),np.array(ref)


class Regression:
    def __init__(self):
        self.xx = np.eye(6)
        self.xy = np.zeros((6,6))
        self.prev = np.zeros((6,6))
        self.one = np.zeros((6,6))
        self.n = 0

    def read(self,initial,fresh):
        dx = (fresh-initial)/SCALE
        result = dict(keep=initial,anchor=initial,replace=fresh,half=(initial+fresh)/2)
        for k,w in [('learn',np.linalg.solve(self.xx,self.xy)),('last',self.one),('omit',self.prev)]:
            result[k] = initial+SCALE*np.clip(dx@w,-2.,2.)
        result['reverse'] = 2*initial-result['learn']
        return result

    def write(self,initial,fresh,label):
        x = (fresh-initial)/SCALE
        y = (label-initial)/SCALE
        self.prev = np.linalg.solve(self.xx,self.xy)
        self.one = np.outer(x,y)/(1.+x@x)
        self.xx += np.outer(x,x)
        self.xy += np.outer(x,y)
        self.n += 1


def movement(player,arm,shift,f,theta,q,ref,side):
    _,goals = fast.recall(player.params,player.limits,arm,shift,f,theta,q,side)
    aim,rate,t = map(np.stack,zip(*goals))
    nominal = np.tile(ref[:5],(5,1))
    u = np.empty((46,5))
    for i in range(len(u)):
        nominal,u[i] = fast.batch(nominal,aim,rate,t[:,None],i,player.limits)
    return u


def revise(player,arm,shift,baseline,f,t,q,ref,theta,side):
    update = f.copy()
    update[2] -= t/60.
    if update[2]<=0.:
        return baseline.copy()
    u = baseline.copy()
    u[t:] = movement(player,arm,shift,update,theta,q,ref,side)[:46-t]
    return u
