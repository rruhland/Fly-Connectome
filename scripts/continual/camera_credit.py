"""Mix a conserved response and an adaptive one using public prediction losses."""
from math import exp
import numpy as np
from .camera_future import DIM,Fit,Learner


class Credit(Learner):
    def __init__(self,prior,scale,weighted=True):
        self.scale = np.array(scale,dtype=float)
        if self.scale.shape!=(2,) or not np.isfinite(self.scale).all() or np.any(self.scale<=0):
            raise ValueError('Expected two positive prediction scales')
        self.weighted = weighted
        self.archive = Fit(prior)
        self.complete = False
        super().__init__(prior)

    @property
    def mass(self):
        return 1./(1.+exp(-self.odds))

    def start(self):
        if self.complete:
            fraction = self.mass if self.weighted else 1.
            self.archive.gram += fraction*(self.reset.gram-8*np.eye(DIM))
            self.archive.target += fraction*(self.reset.target-8*self.prior)
            self.archive.n += self.reset.n
        self.complete = True
        self.online = Fit(self.prior)
        self.online.gram[:] = self.archive.gram
        self.online.target[:] = self.archive.target
        self.online.n = self.archive.n
        self.odds = 0.
        super().start()

    def observe(self,m):
        pred,lesson = super().observe(m)
        if lesson:
            y = np.array(lesson['target'])
            e = lesson['pred']
            gain = (abs(e['frozen']-y)-abs(e['adaptive']-y))/self.scale
            self.odds = min(6.,max(-6.,self.odds+float(gain.mean())))
        if pred:
            p = pred['pred']
            p['adaptive'] = p['online']
            p['online'] = (self.mass*np.asarray(p['adaptive'])+(1-self.mass)*np.asarray(p['frozen'])).tolist()
            pred['mass'] = self.mass
        return pred,lesson
