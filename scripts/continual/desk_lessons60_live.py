"""Use the current observation and earlier motor, without a decision about eligibility."""
import numpy as np

from . import desk_lessons60 as policy
from .desk_stress49 import trial,live


class Session(trial.Session):
    def feedback(self,motor,mode):
        self.learned=motor
        self.mode=mode
        self.history=policy.State()

    def map(self,x,prior,ref,rate):
        if self.learned is None:
            return prior
        return self.learned.rate(x,self.state,self.mode,prior,ref,rate)

    def infer(self,ref,rate,q,dq,cue):
        prior=super().infer(ref,rate,q,dq,cue)
        x=self.history.sense(ref,rate,q,dq,prior,cue,self.when)
        return self.map(x,prior,ref,rate)


def agent(actor,params,motor=None,mode="full",factory=Session):
    side,cues=live.coefficients("side")
    a=factory(actor.weights(),side,actor.estimate().values(),cues=cues,empty=None)
    a.attach(params,0.)
    a.feedback(motor,mode)
    a.noise=0.
    a.vision=live.replay.Optics("paired")
    return a
