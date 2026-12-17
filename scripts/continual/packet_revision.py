"""CL424. Learn whether a new camera prediction explains the eventual error."""
import numpy as np
from . import motion_attention as motor,pulse_feedback as interface,arrival_clock as cam,impact_readout as flight

ROLES = ('original','online','fixed','fresh','last','reverse','frozen')
SCALE = np.array([.03,.03,.01])
K = 4


def change(a,b):
    null = np.zeros(6)
    if b is None or b[4]>=-.85 or b[1]<=cam.PLANE or b[2]<=.78:
        return null,0.
    f,bounce = cam.flight(a)
    g,second = cam.flight(b)
    if bounce<=K/60 or not second:
        return null,0.
    g[2] += K/60
    dv = b[4]-flight.flight(np.array(a[3:]),K/60)[1]
    return g-f,float(dv**2/(dv**2+.16**2))


class Gain:
    def __init__(self):
        self.cross = self.last = 0.
        self.norm = 1.

    def read(self):
        return float(np.clip(self.cross/self.norm,0.,1.5))

    def update(self,d,y):
        z = d[:3]/SCALE
        a,b = z@(y[:3]/SCALE),z@z
        self.cross += a
        self.norm += b
        self.last = float(np.clip(a/(1.+b),0.,1.5))


def writes(stream):
    m = Gain()
    for r in stream:
        if r['later'] is not None:
            m.update(r['weight']*np.array(r['delta']),np.subtract(r['later'],r['f']))
    return m.read()


def schedule(stream,frozen):
    m = Gain()
    rows = []
    for r in stream:
        w,g = r['weight'],m.read()
        rows.append(dict(r,factors=[0.,w*g,w,1.,w*m.last,-w*g,w*frozen],gain=g))
        if r['later'] is not None:
            m.update(w*np.array(r['delta']),np.subtract(r['later'],r['f']))
    return rows


def revise(train,q,u,delta,gain):
    df = gain*np.array(delta)
    if not np.any(df) or q[2]+df[2]<=0.:
        return u.copy()
    new = motor.recall(*train,np.r_[q[:6]+df,q[6]],'small')
    new[K:2*K] += (new[:K]-u[:K]).mean(axis=0)
    new[:K] = u[:K]
    return np.clip(new,-.8,.8)


def commands(train,q,u,r,ref,limits):
    return np.stack([interface.quantize(np.array(ref[:5]),limits,revise(train,q,u,r['delta'],a))
                     for a in r['factors']])
