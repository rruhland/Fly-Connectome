"""CL1902. Delayed camera labels update a running height forecast."""
from dataclasses import dataclass, field
from math import isfinite
from .reversal_margin import strength

PREDICTIONS = ("nominal","carry","latest","first","reverse","foreign")
ROLES = ("base","full",*PREDICTIONS)


@dataclass
class Correction:
    errors: list = field(default_factory=list)

    @property
    def mean(self):
        return sum(self.errors)/(1+len(self.errors))

    def before(self,cue,foreign):
        """Foreign is another chronological estimator for the transfer control only."""
        if cue is None:
            return None
        h = float(cue["nominal"])
        if not isfinite(h):
            raise ValueError("Expected a finite prediction")
        v = self.errors or [0.]
        values = dict(nominal=h,carry=h+self.mean,latest=h+v[-1],
                      first=h+v[0],reverse=h-self.mean,foreign=h+foreign.mean)
        return dict(values=values,count=len(self.errors),
                    scale=dict(base=0.,full=1.,**{k:strength(t) for k,t in values.items()}))

    def observe(self,cue,lesson):
        if cue is None or lesson is None:
            return
        if not isfinite(lesson) or lesson<=0:
            raise ValueError("Expected a positive camera estimate")
        self.errors.append(max(-40.,min(40.,lesson-cue["nominal"])))
