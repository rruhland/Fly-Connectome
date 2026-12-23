"""Measure a stored inverse against the goal of each acknowledged movement."""
from collections import defaultdict

import numpy as np

from .bounce_body import UNIT
from .bounce_recall import Recall


def agreement(change,miss):
    """Signed alignment in encoder ticks with soft resolution floors."""
    size = change@change
    return (float((change@miss)/np.sqrt((.25+size)*(1.+miss@miss))),
            float(size/(.25+size)))


class Endpoint(Recall):
    """Compare candidate changes with the eventual position and velocity error.

    The counterfactual is a direction on the same measured history. The
    model never trains either inverse on a hypothetical command.
    """
    def __init__(self,carry,fresh,bus,mode="goal"):
        if mode not in ("goal","reverse","fresh","carry"):
            raise ValueError("Unknown endpoint rule")
        super().__init__(carry,fresh)
        # Keep Recall's paired reconstruction diagnostic. Mix the commands
        # here instead of using its reconstruction-driven coefficients.
        self.model.coefficient = carry.coefficient
        self.original = self.model.command
        self.model.command = self.command
        self.bus,self.mode = bus,mode
        self.waiting = defaultdict(list)
        self.proposal = None
        self.strength = self.support = self.total_weight = 0.
        self.completed = self.submitted = 0
        self.cost = np.zeros(2)
        self.direction = np.zeros(2)

    def weight(self):
        if self.mode in ("fresh","carry"):
            return float(self.mode=="carry")
        sign = -1 if self.mode=="reverse" else 1
        return float(np.clip(sign*self.strength/(1.+np.sqrt(self.support)),0.,1.))

    def command(self,goal,velocity,remaining):
        saved = self.original(goal,velocity,remaining)
        self.fresh.model.state = self.model.state
        local = self.fresh.model.command(goal,velocity,remaining)
        w = self.weight()
        self.calls += 1
        self.total_weight += w
        if w and np.any(local!=saved):
            self.used += 1
            if self.first is None:
                self.first = self.carry.tick
        # Only score the send query. The preceding private half step has
        # no measured endpoint of its own. Ignore already expired plans.
        if (self.bus.tick%2==0 and self.carry.start is not None
                and 2.<=remaining<=self.carry.horizons[-1]):
            h = 2*int((remaining+1)//2)
            aim = goal+(h-remaining)*velocity
            change = (saved-local)*self.stride/UNIT
            self.proposal = h,aim.copy(),velocity.copy(),change
        if w==0:
            return local
        if w==1:
            return saved
        return local+w*(saved-local)

    def acknowledge(self,reference):
        super().acknowledge(reference)
        if self.proposal is not None:
            h,*_ = self.proposal
            self.waiting[self.carry.tick+h].append(self.proposal)
            self.submitted += 1
            self.proposal = None

    def observe(self,tick,q,reference,*,valid=None):
        super().observe(tick,q,reference,valid=valid)
        self.proposal = None
        motor = self.carry
        for h,aim,velocity,change in self.waiting.pop(tick,()):
            i = h//2-1
            mask = motor.pairs[i]
            if not mask.any():
                continue
            # The table inverse maps the endpoint's position and velocity
            # errors into the same units as the proposed change in command.
            c = motor.prior[i]
            position = (aim-motor.previous)/UNIT
            speed = (velocity-motor.start[2]*self.stride)/UNIT
            errors = np.stack((c[0]*position/h,c[1]*speed))[:,mask]
            delta = change[mask]
            score,support = agreement(delta,errors.sum(axis=0))
            self.strength += score
            self.support += support
            self.direction += [agreement(delta,e)[0] for e in errors]
            self.cost += [np.mean(abs(x[mask])) for x in (position,speed)]
            self.completed += 1

    def reset(self):
        super().reset()
        self.waiting.clear()
        self.proposal = None

    def summary(self):
        return dict(submitted=self.submitted,completed=self.completed,
                    calls=self.calls,changed=self.used,first_tick=self.first,
                    mean_weight=round(self.total_weight/max(1,self.calls),5),
                    final_weight=round(self.weight(),5),
                    strength=round(self.strength,5),support=round(self.support,5),
                    position_velocity_alignment=self.direction.round(5).tolist(),
                    mae_ticks=(self.cost/self.completed).round(5).tolist() if self.completed else None,
                    inverse=self.errors()["rms_ticks"])
