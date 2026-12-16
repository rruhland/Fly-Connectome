"""Direct joint feedback for a desired posture and velocity at a deadline."""
import numpy as np

ROLES = ('online','fixed','zero_speed','teacher')
OPTIONS = tuple((k,s) for k in ROLES for s in (-1,1))


class Lag:
    """Soft alignment of observed motion with recent commanded references."""
    def __init__(self):
        self.history = []
        self.loss = np.zeros(7)
        self.d = np.arange(7)
        self.prior = .5*((self.d-2.)/1.25)**2

    def observe(self,q,ref):
        self.history.insert(0,ref.copy())
        del self.history[7:]
        if len(self.history)<7:
            return 2.
        residual = (np.asarray(self.history)-q)/.04
        self.loss = .92*self.loss+.5*np.sum(residual**2,axis=1)
        cost = self.prior+self.loss
        weights = np.exp(cost.min()-cost)
        return float(self.d@weights/weights.sum())


class Servo:
    def __init__(self,role,limits):
        if role not in ROLES[:-1]:
            raise ValueError(role)
        self.role = role
        self.lag = Lag()
        self.stride = limits[0,:5]

    def step(self,q,ref,goal,velocity,remaining):
        lag = 2. if self.role=='fixed' else self.lag.observe(q,ref)
        v = np.zeros_like(velocity) if self.role=='zero_speed' else velocity
        # Displacement left if we kept the requested final speed. A linearly
        # decreasing extra speed would close this error by the deadline.
        h = remaining-lag
        gap = goal-ref-h*v
        rate = v+gap*(2./max(2.,h+1.))
        return np.clip(rate/self.stride,-.8,.8),lag
