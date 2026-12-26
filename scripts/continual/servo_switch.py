"""CL1352. Predict movement by retrieving protected response functions."""
import numpy as np
from .feedback_motion import Feedback,STEP


class Memory:
    """Share one feature history across stored models and the two live learners."""
    def __init__(self,prior):
        self.prior = prior
        self.pooled = Feedback(prior)
        self.archive = []

    def begin(self):
        self.pooled.reset()
        self.fresh = Feedback(self.prior)
        self.fixed = self.fresh.w.copy()
        self.models = np.array(self.archive).reshape(-1,len(self.fixed))
        n = len(self.archive)
        # Split mass equally between the two live sources and the archive.
        self.mass = np.log(np.r_[1.,1.,np.full(n,1/max(1,n))])
        self.loss = np.zeros(n+2)
        self.pending = self.previous = None

    def tick(self,u,q):
        u,q = np.asarray(u,float),np.asarray(q,float)
        if u.shape!=(3,) or q.shape!=(3,) or not np.isfinite([u,q]).all():
            raise ValueError('Need three finite requested and measured joint angles')
        if self.pending is not None:
            error = abs(self.pending-(q-self.previous))
            self.loss = .97*self.loss+np.minimum(error/STEP,5).mean(axis=1)
        live = self.fresh.tick(u,q)
        pool = self.pooled.tick(u,q)
        x = self.fresh.x
        self.pending = np.vstack([live,pool,self.models@x.T])
        self.previous = q.copy()
        score = self.mass-self.loss
        pi = np.exp(score-score.max())
        pi /= pi.sum()
        base = np.exp(self.mass)
        self.weights = pi
        return dict(recall=pi@self.pending,reset=live,pooled=pool,
                    uniform=(base/base.sum())@self.pending,fixed=x@self.fixed)

    def finish(self):
        self.archive.append(self.fresh.w.copy())
