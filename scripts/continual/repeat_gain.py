"""CL444. Reward-free recurrence error from successive optical forecasts."""
import numpy as np
from . import reciprocal


class Player(reciprocal.Player):
    def __init__(self,*args,role):
        super().__init__(*args)
        self.role = role
        self.effect = self.effect.copy()
        self.nominal = float(self.effect[0,0])
        self.last = None
        self.writes = []

    def update(self,observed):
        deadline,_,incoming = observed
        speed = np.linalg.norm(incoming)
        if self.deadline is not None and deadline>self.deadline+6 and self.tick>self.deadline:
            previous = self.last
            error = previous-speed
            step = .5*error*previous/(.01+previous**2)
            if self.role=='double':
                weight = self.nominal*2
            elif self.role in ('adapt','reverse'):
                weight = self.effect[0,0]+(-step if self.role=='adapt' else step)
            else:
                raise ValueError(self.role)
            self.effect[0,0] = np.clip(weight,-.25,.1)
            self.writes.append([self.tick,float(previous),float(speed),float(self.effect[0,0])])
        self.last = speed
        super().update(observed)
