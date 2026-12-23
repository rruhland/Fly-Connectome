"""Use an unpaired color for the waiting ring only, never for a release."""
from collections import deque
from statistics import median

from .bounce_palette import same
from .bounce_sightline import Sightline, lower_ring


def low_hold(ring,blade,samples,marks,now):
    """Diagnose a steady two-view hold below the acquisition threshold."""
    if ring is None or len(samples)<4:
        return False
    recent = [(s["stamp"],a) for s,(_,a,b) in zip(samples[-16:],marks[-16:],strict=True)
              if a is not None and b is not None and 0<=now-s["stamp"]<=.38]
    if (len(recent)<4 or now-recent[-1][0]>.09 or recent[-1][0]-recent[0][0]<.24
            or any(v[0]-u[0]>.14 for u,v in zip(recent,recent[1:]))):
        return False
    x,y,r = (median(p[j] for _,p in recent) for j in range(3))
    # Use the same 5.5 radii as the desk hold detector. Never suggest a
    # move if the dashed ring itself would leave too little clearance.
    return bool(.65*ring[2]<r<1.45*ring[2] and abs(x-blade[0])<.78*blade[2]
                and 0<blade[1]-y<=5.5*r<blade[1]-ring[1]
                and all(abs(p[0]-x)<.4*r and abs(p[1]-y)<.32*r and abs(p[2]-r)<.22*r
                        for _,p in recent))


class ColorGuide(Sightline):
    def __init__(self,ring,blade):
        super().__init__(ring,blade)
        self.history = deque(maxlen=16)
        self.hue = None
        self.paired = False

    def watch(self,t,table,wrist):
        """Accept only a unique round candidate near the suggested position."""
        if self.done or self.paired:
            return
        x,y,r = self.ring
        options = [c for c in table if abs(c[0]-x)<1.3*r and abs(c[1]-y)<2.6*r
                   and .65*r<c[2]<1.45*r and c[4]<1.3]
        if len(options)>1:
            self.history.clear()
        if len(options)!=1 or wrist is None:
            self.history.append((t,None,None))
            return
        ball = options[0]
        if any(same(ball[3],w[3]) for w in wrist):
            self.paired = True
            return
        if self.hue is None or not same(ball[3],self.hue):
            self.history.clear()
            self.hue = ball[3]
        self.history.append((t,ball[:3],None))

    def update(self,samples,marks,locked):
        if super().update(samples,marks,locked):
            return True
        if (self.done or self.paired or not self.history or not samples
                or self.history[-1][0]!=samples[-1]["stamp"]):
            return False
        target = lower_ring(self.ring,self.blade,list(self.history))
        if target is None:
            return False
        self.changed = dict(sampled=samples[-1]["sampled"],before=list(self.ring),
                            after=list(target),unpaired_color=True)
        self.ring = target
        self.done = True
        return True
