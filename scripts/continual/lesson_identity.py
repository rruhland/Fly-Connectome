"""CL1504. Use past shot difficulty for credit assignment only."""
from dataclasses import dataclass

import numpy as np


# Same public forecast scale as CL908. Avoid its simulation dependencies.
SCALE = np.array([.09, .07, .14, 1., 1., 1.])
FILTERS = ('conditional', 'global', 'exchanged', 'frozen', 'wins', 'faults', 'reset')
ROLES = FILTERS + ('confidence', 'original', 'second')


@dataclass(frozen=True)
class Prior:
    cues: np.ndarray
    outcomes: np.ndarray
    launches: np.ndarray
    value: np.ndarray

    @classmethod
    def fit(cls, cues, outcomes, launches):
        """Assisted prior. The last two outcome axes are practice session and action."""
        x, y, g = np.asarray(cues, float), np.asarray(outcomes), np.asarray(launches)
        if (x.shape != (len(x), 6) or not np.isfinite(x).all() or y.shape != (len(x), 2, 2)
                or y.dtype != bool or g.shape != (len(x),) or len(set(g)) < 4):
            raise ValueError('Need paired awards on four or more launches')
        rates = np.array([y[g == k].mean(axis=0) for k in np.unique(g)])
        return cls(x, y, g, (.5 + rates.sum(axis=0))/(1 + len(rates)))

    def choice(self, probability):
        expected = (1-probability)*self.value[0] + probability*self.value[1]
        return int(expected[1] > expected[0])

    def estimates(self, cue, action, role):
        if role == 'global':
            return self.value[:, action]
        cue = np.asarray(cue, float)
        if cue.shape != (6,) or not np.isfinite(cue).all():
            raise ValueError('Bad public cue')
        distance = np.sum(((self.cues-cue)/SCALE)**2, axis=1)
        used = set()
        indices = []
        for i in np.argsort(distance, kind='stable'):
            if self.launches[i] not in used:
                indices.append(int(i))
                used.add(self.launches[i])
                if len(indices) == 4:
                    break
        if role == 'exchanged':
            indices = (np.asarray(indices) + len(self.cues)//2) % len(self.cues)
        local = self.outcomes[indices, :, action].sum(axis=0)
        return (local + 2*self.value[:, action])/6


class Memory:
    """One scalar is carried between shots. No access to the grader or current setup."""

    def __init__(self, prior, role='conditional'):
        if role not in ROLES:
            raise ValueError(role)
        self.prior, self.role = prior, role
        self.probability = .5
        self.action = int(role == 'second')
        self.confidence = 0

    def choose(self):
        if self.role in FILTERS:
            return self.prior.choice(self.probability)
        return self.action

    def observe(self, cue, action, win):
        """Return probability after the award but before a possible change."""
        if type(win) is not bool or action not in (0, 1):
            raise ValueError('Expected a selected action and one boolean award')
        if self.role == 'confidence':
            self.confidence = min(2, self.confidence + (1 if win else -1))
            if self.confidence < 0:
                self.action = 1-self.action
                self.confidence = 0
        if self.role not in FILTERS or self.role == 'frozen':
            return self.probability
        p = self.probability
        if self.role != ('faults' if win else 'wins'):
            rates = self.prior.estimates(cue, action, self.role)
            a, b = rates if win else 1-rates
            p = float(p*b/((1-p)*a + p*b))
        self.probability = .1 + .8*p
        return p
