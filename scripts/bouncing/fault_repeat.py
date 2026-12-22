"""Body 10. New disturbances, with matched online, frozen and cold inverses."""
from pathlib import Path

import numpy as np

from . import fault_score as study
from .encounter import LAST_ROLES

ROOT = Path("artifacts/real_bouncing/body10")
PANELS = dict(standard=(14401,{}),loaded=(14501,study.BASE["load"][1]),
              mixed=(14601,study.BASE["mixed"][1]))
ROLES = dict(clean="pan",pan="pan",last=LAST_ROLES["pan"],
             frozen=LAST_ROLES["pan_frozen"],cold=LAST_ROLES["pan_cold"])


class Challenge(study.Disturbance):
    def __init__(self,panel,seed):
        super().__init__(panel,seed)
        self.pulses = {}
        tick = 16
        while tick<360:
            axis = self.rng.integers(0,5)
            size = self.rng.choice([-1.,1.])*self.rng.uniform(1.5,3.8)
            self.pulses[tick] = axis,np.deg2rad(size)
            tick += 2*self.rng.integers(9,20)

    def sensor(self,t,actual):
        self.truth.append(actual.copy())
        q = actual.copy()
        if self.panel in ("mixed","loaded") and t>=0:
            q[:5] += np.deg2rad(self.rng.normal(0.,.04,5))
            if t in self.pulses:
                j,delta = self.pulses[t]
                q[j] += delta
        return q


if __name__=="__main__":
    model = study.bench.CL694()
    study.report([row for panel in PANELS for row in study.run(panel,model,
        panels=PANELS,roles=ROLES,disturbance=Challenge,root=ROOT)],ROLES)
