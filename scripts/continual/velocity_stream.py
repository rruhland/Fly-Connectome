"""CL406. Update the sensor scale from observed displacement during execution."""
import numpy as np
from . import motion_attention as motor,arrival_clock as cam

ROLES = ('supplied','fixed','carry','reset','prior','last','no_bridge')
GRID = np.linspace(-.28,.28,57)
START = np.exp(-.5*(GRID/.12)**2)
START /= START.sum()


def measure(previous,current):
    if current is None or previous is None:
        return
    mean = .5*(current[3:]+previous[3:])
    if mean@mean<1.e-6:
        return
    rate = (current[:3]-previous[:3])@mean*60/(mean@mean)
    if rate>0.:
        return np.log(rate)


def step(belief,z):
    if z is None:
        return belief
    pre = .975*belief+.025*START
    likelihood = np.exp(-.5*((GRID-z)/.032)**2)
    w = pre*(.003+likelihood)
    return w/w.sum()


def history(prior,packets):
    p,r = prior,START
    log = []
    for t,x in enumerate(packets):
        z = measure(packets[t-1],x) if t else None
        p,r = step(p,z),step(r,z)
        log.append([float(q@GRID) for q in (p,r,step(START,z))])
    return np.array(log),p


def move(observer,train,first,sign,factors,bridge):
    keys,values = train
    def read(gain):
        x = first.copy()
        x[3:] *= gain
        f = observer.predict(*cam.features(x))
        return motor.recall(keys,values,np.r_[f,sign],'small')
    issued = np.empty((46,5))
    total = np.zeros(5)
    for i,v in enumerate(factors):
        u = read(v)
        debt = u[:i].sum(axis=0)-total
        issued[i] = np.clip(u[i]+(.25*debt if bridge else 0.),-.8,.8)
        total += issued[i]
    for i in range(len(factors),len(issued)):
        debt = u[:i].sum(axis=0)-total
        issued[i] = np.clip(u[i]+(.25*debt if bridge else 0.),-.8,.8)
        total += issued[i]
    return issued


def commands(observer,train,original,sign,first,log):
    a,b,c = np.exp(log.T)
    return np.stack([move(observer,train,original,sign,[1.],False),
                  move(observer,train,first,sign,[1.],False),
                  move(observer,train,first,sign,a,True),move(observer,train,first,sign,b,True),
                  move(observer,train,first,sign,a[:1],False),move(observer,train,first,sign,c,True),
                  move(observer,train,first,sign,a,False)])
