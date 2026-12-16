"""CL316. Recompute a contact effect from recent visible positions."""
import numpy as np
from . import arrival_feedback as motor

ROLES = ('steer','level')
VIEWS = ('wrist','hybrid')
RISE = .14
CAP = 120


class Flight:
    def __init__(self):
        self.recent = []

    def update(self,tick,x,plane):
        if x is None:
            return None
        if self.recent:
            last,prev = self.recent[-1]
            if tick-last>3 or x[5]-prev[5]>.65:
                self.recent.clear()
        self.recent = self.recent[-5:]+[(tick,np.array(x))]
        if len(self.recent)<3:
            return None
        time = np.array([i-tick for i,_ in self.recent])/60.
        points = np.stack([y[:3] for _,y in self.recent])
        points[:,2] += 4.905*time*time
        v,p = np.linalg.lstsq(np.column_stack([time,np.ones(len(time))]),points,rcond=None)[0]
        disc = v[2]**2+19.62*(p[2]-plane)
        if disc<=0:
            return None
        dt = (v[2]+np.sqrt(disc))/9.81
        if dt<=0 or dt>.75:
            return None
        return tick+60*dt,p[:2]+dt*v[:2],v-[0.,0.,9.81*dt]


class Player:
    def __init__(self,arm,limits,role,factor,offset):
        self.arm = arm
        self.factor,self.offset,self.role = factor,offset,role
        self.servo = motor.Servo('fixed',limits)
        self.flight = Flight()
        self.tick = self.writes = 0
        self.deadline = None

    def initialize(self,q):
        self.rest = q.copy()
        self.rest[4] -= self.offset
        pose = self.arm.pose(q)[0]
        self.center = pose[:3]
        self.normal = pose[3:]
        self.jac = self.arm.tangent(q)
        # Regularize orientation changes by vertical and lateral displacement.
        basis = np.vstack((self.jac[3:],self.jac[:3]/.20))
        self.tilt = np.linalg.solve(basis.T@basis+.01*np.eye(5),self.jac[3:].T)

    def effect(self,at,incoming):
        if self.role=='level':
            return self.rest,np.zeros(5)
        vz = np.sqrt(19.62*RISE)
        target = np.r_[(self.center[:2]-at)*(4.905/vz),vz]
        jump = target-incoming
        normal = jump/np.linalg.norm(jump)
        aim = self.rest+self.tilt@(normal-self.normal)
        speed = incoming@normal+np.linalg.norm(jump)/self.factor
        axis = normal@self.jac[:3]
        rate = axis*speed/(60*(axis@axis+1.e-8))
        return aim,rate

    def step(self,x,q,ref):
        i = self.tick
        self.tick += 1
        if i==0:
            self.initialize(q)
        estimate = self.flight.update(i,x,self.center[2]+.026)
        if estimate is not None:
            self.deadline,at,incoming = estimate
            self.aim,self.rate = self.effect(at,incoming)
            self.writes += 1
        if self.deadline is None or i>=self.deadline+2:
            return np.zeros(5)
        return self.servo.step(q,ref,self.aim,self.rate,self.deadline-i)[0]
