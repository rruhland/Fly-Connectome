"""A first descending flight gives a posture, speed and deadline to the CL308 servo."""
import numpy as np
from . import arrival_feedback as control

ROLES = ('learned','constant','zero','reverse','uncalibrated')
RISES = (.09,.21)
SENSE = 8


def learn(data):
    valid = (data['a']<=2)&np.isfinite(data['target'][:,1]).all(1)
    n = data['n'][valid]
    v = data['incoming'][valid]
    approach = ((data['velocity'][valid]-v)*n).sum(1)
    jump = ((data['target'][valid,1]-v)*n).sum(1)
    return float((approach@jump)/(approach@approach)),len(n)


def arrival(rows,plane):
    t,z = np.asarray(rows).T
    t = t/60
    v,b = np.linalg.lstsq(np.column_stack((t,np.ones_like(t))),z+4.905*t*t,rcond=None)[0]
    squared = v*v+19.62*(b-plane)
    if squared<=0:
        return None
    speed = np.sqrt(squared)
    return 60*(v+speed)/9.81,-speed


class Drop:
    def __init__(self,arm,limits,role,rise,factor,offset):
        self.motor = control.Servo('fixed',limits)
        self.arm = arm
        self.offset = 0. if role=='uncalibrated' else offset
        self.goal = sum(RISES)-rise if role=='reverse' else rise
        self.factor = 1.8 if role=='constant' else factor
        self.role = role
        self.samples = []
        self.tick = 0
        self.deadline = None

    def step(self,x,q,ref):
        i = self.tick
        self.tick += 1
        if not i:
            home = q.copy()
            self.aim = home.copy()
            self.aim[4] -= self.offset
            self.plane = self.arm.pose(home)[0,2]+.026
            self.axis = self.arm.tangent(home)[2]
        if i<SENSE and x is not None:
            self.samples.append((i,x[2]))
            if len(self.samples)>=3:
                est = arrival(self.samples,self.plane)
                if est is not None:
                    deadline,incoming = est
                    self.deadline = deadline
                    out = np.sqrt(19.62*self.goal)
                    speed = incoming+(out-incoming)/self.factor
                    self.velocity = self.axis*(speed/60)/(self.axis@self.axis+1.e-8)
                    if self.role=='zero':
                        self.velocity[:] = 0.
        if self.deadline is None or i>=self.deadline+2:
            return np.zeros(5)
        return self.motor.step(q,ref,self.aim,self.velocity,self.deadline-i)[0]
