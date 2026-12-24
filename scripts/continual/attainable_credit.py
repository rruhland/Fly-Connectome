"""CL959. Learn from a steering residual in the range of the actual pitch readout."""
from contextlib import contextmanager
from math import radians
from pathlib import Path
import sys
from unittest.mock import patch

from . import shaft_transfer as study
from .flight_error import JUMP
from .shaft_transfer import job, prior, trial

ROOT = Path('artifacts/cl959_attainable_credit')
ROLES = ('broad', 'one_sided')
LIMIT = JUMP*radians(4)


def constrain(goal, velocity, prediction, one_sided):
    lower, upper = -LIMIT-velocity, LIMIT-velocity
    censored = goal > upper or goal < lower
    covered = (goal > upper and prediction >= upper) or (goal < lower and prediction <= lower)
    return max(lower, min(upper, goal)), censored, not (one_sided and covered)


def stream(initial):
    memory = {k: initial for k in ROLES}

    class Attainable(study.Base):
        def __init__(self, role, origin):
            super().__init__(role, origin)
            self.policy_xx, self.policy_xy = memory[role]
            self.velocities = []

        def update(self, encoder, view, effect, note, active):
            self.velocities.append(None if not view else float(view['vy']))
            xx, xy = self.policy_xx, self.policy_xy
            label = super().update(encoder, view, effect, note, active)
            if not label:
                return
            x = label['position']
            goal, out, use = constrain(label['target'], self.velocities[label['source']], (xy/xx)*x,
                                       self.role == 'one_sided')
            self.policy_xy = xy + x*goal if use else xy
            self.policy_xx = xx + x*x if use else xx
            memory[self.role] = self.policy_xx, self.policy_xy
            return dict(label, raw=label['target'], target=goal, clipped=out, used=use,
                        coefficient=self.coefficient())

    return Attainable


@contextmanager
def experiment():
    with patch.multiple(job.room, offers=study.offers, jobs=study.jobs, CAL=study.CAL), \
            patch.multiple(job, ROOT=ROOT, STATE=prior.STATE, ROLES=ROLES, bind=trial.bind), \
            patch.multiple(trial, ROLES=ROLES, Steering=stream(study.archive())):
        yield


if __name__ == '__main__':
    with experiment():
        trial.generate(int(sys.argv[1]))
