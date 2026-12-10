"""Repeat the frozen face mode at an ordinary public receive cue, without a solver."""
import numpy as np

from . import tt511_departure_action as coupled
from . import tt521_shadow_reference as separated
from . import tt516_practice_corpus as public


def next_age(prior, x):
    """Read the original public phase clock without advancing its observations."""
    age = prior.age + 1 if 0 <= prior.age < 4 else -1
    if x is not None and x[4] > .9:
        age = -1
    possible = x is not None and x[4] < -.9 and -1.62 < x[1] < -.49 and x[2] > .77
    if possible and prior.tick >= prior.next:
        age = 0
    return age


class Repeat:
    DOSE = .04

    def __init__(self, *args, **kwargs):
        super().__init__()
        self.armed = True
        self.starts = []
        self.completed_moves = []

    def command(self, x, q, ref, stride, lo, hi):
        # Re-arm only after an actually observed outward flight has reached
        # the ordinary side of the table. No reward, native contact or ID gate.
        if x is not None and x[4] > .7 and x[1] > -.20:
            self.armed = True
        predicted = next_age(self.prior, x)
        begin = (self.armed and not (self.enabled and not self.finished)
                 and predicted > 0 and public.admitted(x))
        if begin:
            self.completed_moves.extend(self.moves)
            self.configure('tilt', self.DOSE)
            self.armed = False
            self.starts.append(dict(t=self.calls, x=np.asarray(x).tolist(),
                                    q=np.asarray(q).tolist(), ref=np.asarray(ref).tolist(),
                                    amount=self.DOSE, public_phase=predicted))
        out = super().command(x, q, ref, stride, lo, hi)
        if self.prior.age != predicted:
            raise ValueError('Prospective public phase differs from actual unchanged observer')
        return out


class Coupled(Repeat, coupled.Player):
    pass


class Shadow(Repeat, separated.Player):
    pass


class Zero(Shadow):
    DOSE = 0.


def moves(actor):
    return actor.completed_moves + actor.moves
