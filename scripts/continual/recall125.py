"""A bounded episodic memory. No access to outcomes or environment metadata."""
from math import exp,fsum

from .lift_bank123_memory import Memory,WIDTH,predict


def match(a,b):
    """Relative evidence that the two noisy initial reversals are similar."""
    # Equivalent rebound speed, exposure age, lateral offset, lateral speed
    # and image interval. All at or before the first activated observation.
    diffs=[(a[i]-b[i])/s for i,s in ((7,.24),(4,.014),(5,.022),(6,.16),(3,.030))]
    return -.5*sum(min(x*x,12.) for x in diffs)


class Context:
    def __init__(self,kind):
        if kind not in ("recall","carry","reset","boundary"):
            raise ValueError(kind)
        self.kind=kind
        self.recent=Memory()
        self.past=[]

    def add(self,cue,lesson):
        if self.kind=="reset" or lesson is None:
            return
        self.recent.add(lesson)
        self.past.append((tuple(cue),tuple(lesson)))
        self.past=self.past[-40:]

    def read(self,cue,forest):
        if self.kind!="recall" or not self.past:
            return predict(forest,self.recent.info(cue))
        # Keep an old lesson accessible even after intervening attempts. A
        # prior for no matching encounter avoids forcing the wrong context.
        weights=[exp(match(cue,z)-.11*i) for i,(z,_) in enumerate(reversed(self.past))]
        total=fsum(weights)
        fitted=Memory()
        values=[row for _,row in reversed(self.past)]
        mean=[fsum(w*v[k] for v,w in zip(values,weights,strict=True))/total for k in range(WIDTH)]
        fitted.add(mean)
        prior=predict(forest,Memory().info(cue))
        recent=predict(forest,self.recent.info(cue))
        local=predict(forest,fitted.info(cue))
        fresh=.15
        last=weights[0]
        # Compare predicted utility for feedback functions, never joint
        # vectors that may require incompatible movement histories.
        return tuple((fresh*a+last*b+total*c)/(fresh+last+total)
                for a,b,c in zip(prior,recent,local,strict=True))

    def select(self,cue,forest):
        if cue is None:
            return 0
        u=self.read(cue,forest)
        return max(range(len(u)),key=u.__getitem__)
