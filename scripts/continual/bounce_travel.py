"""Infer pending pitch travel from only encoders and acknowledged targets."""
import numpy as np

from .bounce_body import vector
from .bounce_pitch import PITCH


class Travel:
    """Compete short response histories independently on the three pitch axes.

    The model bank is approximate. Each member integrates acknowledged
    references from a resting pose at 30 Hz, in degrees. Only prediction
    errors on observed feedback adjust its weight. Predictions at longer
    horizons assume no more writes, never fit to hypothetical commands.
    """
    def __init__(self):
        # Delay in 1/3-tick units, speed in degrees/s, change of speed
        # in degrees/s² and dead travel in degrees.
        axes = np.meshgrid([2,5,7],[0,5,12,22,34],[180,600],[.15,.6],indexing="ij")
        self.delay,self.speed,self.accel,self.slack = [x.reshape(-1,1) for x in axes]
        self.q = np.zeros((len(self.speed),3))
        self.velocity = np.zeros_like(self.q)
        self.loss = np.zeros_like(self.q)
        self.origin = self.home = self.expected = self.measured = None
        self.queue = np.zeros((4,3))
        self.samples = 0

    def observe(self,q,reference):
        q,reference = vector(q),vector(reference)
        if self.measured is not None:
            raise ValueError("Missing acknowledged pitch target")
        if self.home is None:
            self.home,self.origin = reference,q
        elif not np.allclose(reference,self.expected,atol=1.e-8,rtol=0):
            raise ValueError("Discontinuous pitch history")
        self.measured = np.degrees((q-self.origin)[PITCH])
        # Bound the contribution of isolated feedback errors. Old evidence
        # loses influence as the load or direction changes.
        self.loss = .85*self.loss+np.minimum(abs(self.q-self.measured),1.)
        self.samples += 1

    def weights(self):
        score = self.loss-self.loss.min(axis=0)
        w = np.exp(-score/.32)
        return w/w.sum(axis=0)

    def step(self,q,v,queue,target):
        queue = np.vstack((target,queue[:3]))
        for s in range(3):
            goal = queue[(self.delay[:,0]+2-s)//3]
            gap = goal-q
            room = np.maximum(0.,abs(gap)-self.slack)
            rate = np.sign(gap)*np.minimum(self.speed,np.sqrt(2*self.accel*room))
            v = v+np.clip(rate-v,-self.accel/90,self.accel/90)
            q = q+v/90
        return q,v,queue

    def paths(self,target,ticks):
        """Cumulative displacement in degrees over the next command intervals."""
        if self.measured is None:
            raise ValueError("Expected new pitch feedback")
        offset = np.degrees((vector(target)-self.home)[PITCH])
        q,v,queue = self.q,self.velocity,self.queue
        out = []
        for _ in range(ticks):
            q,v,queue = self.step(q,v,queue,offset)
            out.append(q-self.q)
        return np.asarray(out)

    def acknowledge(self,issued):
        if self.measured is None:
            raise ValueError("Expected pitch feedback before acknowledgement")
        self.expected = vector(issued)
        target = np.degrees((self.expected-self.home)[PITCH])
        self.q,self.velocity,self.queue = self.step(self.q,self.velocity,self.queue,target)
        self.measured = None


class PendingLift(Travel):
    """Leave upward increments intact while a loaded axis catches its target."""
    def retain(self,reference):
        if self.samples<=5:
            return np.ones(3)
        target = np.degrees((reference-self.home)[PITCH])
        # Positive pitch lowers the blade in this pose. A positive gap
        # means that some of the earlier lift is still pending.
        gap = np.clip((self.measured-target-.3)/.8,0.,1.)
        paths = self.paths(reference,3)[-1]
        lift = (np.maximum(0.,-paths)*self.weights()).sum(axis=0)
        return 1.-gap*np.clip(lift/.5,0.,1.)

    def apply(self,q,reference,action):
        self.observe(q,reference)
        result = vector(action)
        if np.any(result[PITCH]>0.):
            result[PITCH] = np.minimum(result[PITCH],result[PITCH]*self.retain(reference))
        return result
