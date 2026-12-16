"""CL328. Infer changed command delivery while playing, with no driver telemetry."""
import numpy as np
from . import weighted_coordination as memory,credit_cue,recall_motor


class Player:
    def __init__(self,arm,models,online):
        self.arm = arm
        self.player = recall_motor.Motor(False)
        self.estimate = memory.Map('carry' if online else 'frozen',models)
        self.servo = memory.prior.servo.Servo('fixed',self.player.limits)

    def begin(self,sign):
        self.sign = sign
        self.requests = []
        self.t = 0

    def point(self):
        self.active = self.waiting = False
        self.u = []
        self.obs = []

    def step(self,paid,x,q):
        q = memory.sensor.encoder(np.array(q[:5]))
        if self.active and len(self.obs)<=memory.WINDOW:
            self.obs.append(q)
            if len(self.obs)==memory.WINDOW+1:
                self.estimate.update(np.stack(self.obs),self.obs[0],np.stack(self.u),self.player.limits)
        if paid:
            self.waiting = True
            self.active = False
        if self.waiting and credit_cue.eligible('credit',x,True) and x[1]>recall_motor.cam.PLANE:
            self.waiting = False
            self.active = True
            self.obs,self.u = [q],[]
            self.ref = q.copy()
            self.transform = self.estimate.read()
            self.inverse = np.linalg.inv(self.transform)
            h = dict(x=x,q=q,ref=self.ref)
            self.aim,self.rate,self.clock = memory.target(self.player,self.arm,h,self.sign)
            self.requests.append(dict(tick=self.t,sign=self.sign,clock=self.clock,history=self.estimate.n,
                weight=self.estimate.compare.weight() if self.estimate.compare else 0.,
                transform=self.transform.tolist()))
            self.sign *= -1
        self.t += 1
        if not self.active or len(self.u)>=min(46,int(np.ceil(self.clock+2))):
            return np.zeros(5)
        stride,lo,hi = self.player.limits[:,:5]
        rate = self.servo.step(q,self.ref,self.aim,self.rate,self.clock-len(self.u))[0]
        issued = np.clip(self.inverse@rate,-.8,.8)
        self.ref = np.clip(self.ref+stride*np.clip(self.transform@issued,-.8,.8),lo,hi)
        self.u.append(issued)
        return issued
