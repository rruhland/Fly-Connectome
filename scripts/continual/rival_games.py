"""CL1970. Continuous early preparation during a native game, public inputs only."""
from dataclasses import dataclass
import numpy as np

from . import rival_rgb_fit as fit
from . import rival_reach_transfer as motion


@dataclass(frozen=True)
class Models:
    early: tuple
    low: object
    wide: object


class Controller:
    def __init__(self,ordinary,models):
        self.ordinary = ordinary
        self.models = models
        self.limits = ordinary.player.bank.limits[:,:5]

    def begin(self,sign):
        self.ordinary.begin(sign)
        self.trials = []
        self.samples = []

    def point(self):
        self.ordinary.point()
        self.home = self.start = self.charge = self.finish = self.now = None
        self.current = self.branch = None
        self.sign = 0
        self.track = []
        self.lens = []
        self.tick = 0

    def wants_view(self):
        t = self.ordinary.phase
        return self.start is not None and 0<=t-self.start<=2 and t%2==0

    def early(self,t):
        features = fit.basis(self.track,self.lens)
        return fit.predict(self.models.early,features) if features is not None else None

    def forecast(self,t):
        predicted = self.early(t)
        self.sign = motion.choice(predicted)
        self.current = dict(t=t,guess=None if predicted is None else predicted.tolist(),side=self.sign)
        self.trials.append(self.current)
        self.charge = None
        self.first = None
        self.direction = 0
        self.branch = None
        return self.sign

    def prepare(self,t,receipt,x,ref):
        if receipt:
            self.charge = t
        target = self.home+np.array([.55*self.sign,.68,1.15,-.08,.25*self.sign])
        limit = .48
        if self.charge is not None:
            k,limit = t-self.charge,.65
            if self.first is None and x is not None and x[4]<-.85:
                self.first = k
                if k<=14 and x[2]<1.12 and x[1]<1.2:
                    self.direction = int(np.sign(x[0]+.6*x[3]))
            if self.first is None and k<14:
                pass
            elif self.direction and k-self.first<9 and self.direction==self.sign:
                target = self.home+np.array([1.15*self.sign,.75,1.36,-.07,.87*self.sign])
            else:
                target = self.home
        return np.clip((target-ref)/self.limits[0],-limit,limit)

    def cue(self,t,ref,f):
        self.finish = t
        self.gap = (ref-self.home)/self.limits[0]
        self.branch,self.drive,_ = motion.drive(self.models.low,self.models.wide,self.home,ref,
                                                self.sign,f,np.zeros((46,5)),self.limits)
        self.current.update(cue=t,branch=self.branch,direction=self.direction,ref=ref.tolist())

    def command(self,t,u):
        if self.branch=="rejoin":
            if abs(self.gap).max()<1.e-10:
                return u
            now = np.clip(u-self.gap,-.8,.8)
            self.gap += now-u
            return now
        k = t-self.finish
        return self.drive[k] if k<len(self.drive) else np.zeros(5)

    def step(self,receipt,x,q,ref,view):
        ordinary = self.ordinary
        t = ordinary.phase
        if self.home is None:
            self.home = ref[:5].copy()
        if self.wants_view():
            self.samples.append([t,view])
        elif view is not None:
            raise ValueError("unexpected view")
        if self.start is not None and 0<=t-self.start<=4:
            self.track.append(x)
            self.lens.append(view)
            if t==self.start+4:
                self.forecast(t)
        n = len(ordinary.requests)
        # The practiced ordinary movement is relative to the stored home anchor.
        # Recovery itself always uses the real reference.
        undo = ordinary.recovering and (receipt or ordinary.waiting) and self.sign
        u = ordinary.step(receipt,x,q,self.home if undo else ref)
        req = ordinary.requests[-1] if ordinary.requests else {}
        if req.get("recovery")==t:
            self.start = t+4
            self.track,self.lens = [],[]
            self.sign = 0
            self.branch = None
        if not self.sign:
            return u
        if len(ordinary.requests)>n:
            self.cue(t,ref[:5],ordinary.player.f)
        if self.branch is None:
            return self.prepare(t,receipt,x,ref[:5])
        return self.command(t,u)
