"""CL426. Learn which past body movement corresponds to a new visual observation."""
import numpy as np
from . import image_delay as timing,stereo_body as stereo
from .image_delay import interface

AGES = np.arange(9)
ROLES = ('carry','reset','fixed','latest')


def cameras(arm,files):
    files.update(stereo.ROOT/f'prior.{suffix}' for suffix in ('json','npz'))
    meta,train = stereo.load('prior')
    rays = stereo.rays(train['red'],meta['optics'])
    position = arm.pose(train['q'])[:,:3]
    return np.stack([stereo.calibrate(position,p) for p in rays.transpose(1,0,2)]),meta['optics']


def observe(raw,optics):
    views = []
    for k in stereo.cam.VIEWS:
        u = stereo.dot(stereo.cam.red(raw[k]))
        if u is None:
            return None
        views.append(((u-optics[k]['center'])/optics[k]['focal']).tolist())
    return views


class Delay:
    def __init__(self,role):
        self.role = role
        self.n = 0
        self.reset()

    def reset(self):
        self.cost = np.zeros(len(AGES))
        self.age = 3

    def update(self,visual,body):
        # Only differences in motion carry information about the delay.
        # Score all lags even on uninterrupted motion with a weak time signal.
        if self.role=='fixed' or np.max(np.linalg.norm(body,axis=1))<.008:
            return
        error = np.sum((body-visual)**2,axis=1)
        penalty = np.log1p(error/.008**2)
        self.cost = (0. if self.role=='latest' else .72)*self.cost+penalty-penalty.min()
        self.age = int(np.argmin(self.cost+.001*(AGES-self.age)**2))
        self.n += 1


class Tracker:
    def __init__(self,arm,cameras,role):
        self.arm,self.cameras = arm,cameras
        self.delay = Delay(role)

    def point(self):
        self.previous = None
        self.pose = []

    def step(self,q,rays):
        self.pose.append(self.arm.pose(interface.sensor.encoder(q[:5]))[0,:3])
        if rays is None:
            return
        pos = stereo.locate(np.array(rays),self.cameras)
        if pos is None:
            return
        t = len(self.pose)-1
        if self.previous is not None:
            start,origin = self.previous
            if start>=AGES[-1] and t-start<=8:
                delta = np.array([self.pose[t-a]-self.pose[start-a] for a in AGES])
                self.delay.update(pos-origin,delta)
        self.previous = t,pos


class Movement:
    def __init__(self,rates,clock,limits):
        self.u,self.clock,self.limits = rates,clock,limits
        self.curves = {}
        self.index = 0
        self.issued = np.zeros(5)

    def step(self,ref,age):
        i = self.index
        if i>=len(self.u):
            return np.zeros(5)
        if age not in self.curves:
            self.curves[age] = timing.repay(self.u,self.clock,age)
        v = self.curves[age]
        difference = v[:i].sum(0)-self.issued
        cmd,_ = interface.issue(v[i]+.25*difference,ref[:5],self.limits)
        self.index += 1
        self.issued += cmd
        return cmd
