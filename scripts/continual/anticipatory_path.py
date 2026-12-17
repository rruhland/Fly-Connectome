"""CL430. Read the likely future motor query on each incoming frame."""
import numpy as np
from . import arrival_clock as cam, motion_attention as motor, image_delay as timing

ROLES = ('wait','project','online','reset','frozen','future')
AGES = (0,6)
SCALE = np.array([.08,.08,.04,.45,.45,.8,4.])
HORIZON = 68


def query(observer,x):
    return observer.predict(*cam.features(x))


def anticipate(observer,x,prev):
    if x is None or x[4]>=-2. or not .15<x[1]<1.:
        return None
    p,v = np.array(x[:3]),np.array(x[3:])
    a = -.13*np.linalg.norm(v)*v-[0.,0.,9.81]
    dt = (p[1]-.11)/(-v[1])
    dt = (p[1]-.11)/max(1.,-v[1]-.5*dt*a[1])
    f = query(observer,np.r_[p+dt*v+.5*dt**2*a,v+dt*a])
    prior = np.r_[f,dt*60]
    innovation = np.zeros(3)
    missing = prev is None or prev[4]>=-2.
    if not missing:
        innovation = np.clip(v-prev[3:]-a/60,-1.,1.)
    feature = np.r_[1.,p[0]/.3,(p[2]-1.3)/.2,dt*10,v[0],v[1]+4.,v[2],
                    innovation*4.,float(missing),dt*10*(v[1]+4.)]
    return prior,feature


class Predictor:
    def __init__(self):
        self.gram = 8.*np.eye(12)
        self.cross = np.zeros((12,7))
        self.n = 0

    def read(self,item):
        prior,x = item
        delta = x@np.linalg.solve(self.gram,self.cross)
        return prior+np.clip(delta,-1.,1.)*SCALE

    def learn(self,examples):
        for (prior,x),target in examples:
            self.gram += np.outer(x,x)
            self.cross += np.outer(x,np.clip((target-prior)/SCALE,-2.,2.))
        self.n += len(examples)


def observe(observer,track):
    return [anticipate(observer,x,track[i-1] if i else None) for i,x in enumerate(track[:-1])]


def examples(seq,final):
    return [(item,np.r_[final,len(seq)-i]) for i,item in enumerate(seq) if item is not None]


def readout(seq,final,memory):
    for i,item in enumerate(seq):
        if item is None:
            yield [None]*len(ROLES)
            continue
        yield [None,item[0],*(m.read(item) for m in memory),np.r_[final,len(seq)-i]]


def trajectory(train,f,sign,offset):
    f = f.copy()
    f[2] = max(.18,f[2])
    u = motor.recall(*train,np.r_[f,sign],'small')
    # Stretch the early part when there is extra time. Cap the stretch
    # to keep the phase monotone for unusually slow initial detections.
    return timing.repay(u,60*f[2],max(offset,-.58*60*f[2]))


def commands(train,final,sign,ref,limits,predictions,age,wait=False):
    start = np.asarray(ref[:5])
    pos = start.copy()
    issue = timing.interface.issue
    lead = len(predictions)
    out = np.zeros((HORIZON,5))
    for i,pred in enumerate(predictions):
        if pred is None:
            continue
        u = trajectory(train,pred[:6],sign,age-i-max(0.,pred[6]))
        target = timing.interface.quantize(start,limits,u[:i+1]).sum(0)
        sent = out[age:age+i].sum(0)
        out[age+i],pos = issue(u[i]+.25*(target-u[i]-sent),pos,limits)
    # From here the ordinary packet is actually available.
    count = 0 if wait else lead
    u = trajectory(train,final,sign,age-count)
    gap = np.zeros(5)
    if count:
        gap = timing.interface.quantize(start,limits,u[:count]).sum(0)-out[age:age+lead].sum(0)
    for i,cmd in enumerate(u[count:]):
        out[age+lead+i],pos = issue(cmd+.25*gap,pos,limits)
        gap *= .75
    return out
