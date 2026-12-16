"""CL327. Continuously adapt in the background and apply a graded correction."""
from . import motor_evidence as evidence
from .forward_coordination import forward,fit,target,issue,sensor,prior,EYE,WINDOW

ROLES = ('carry','frozen','first','automatic','constant','reverse','simple','latest','raw','diagonal','last','supplied')


class Map:
    def __init__(self,role,lag):
        self.role = role
        self.n = 0
        if role in ('carry','constant','latest','reverse'):
            self.compare = evidence.Evidence(lag)
            self.memory = self.compare.memory
        else:
            self.compare = None
            self.memory = evidence.policy.Map('carry' if role=='automatic' else role,lag)

    def read(self):
        m = self.memory.read()
        if self.compare is None:
            return m
        w = self.compare.weight()
        if self.role=='latest':
            w = evidence.probability(self.compare.last)
        if self.role=='constant':
            w = .5
        if self.role=='reverse':
            w = 1.-w
        return EYE+w*(m-EYE)

    def update(self,observed,ref,issued,limits):
        source = self.compare if self.compare is not None else self.memory
        source.update(observed,ref,issued,limits)
        self.n += 1
