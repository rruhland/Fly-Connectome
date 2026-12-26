"""CL1192. Compare and combine table motor experience with generic assumptions."""
import numpy as np

from .cross_axis import Response,STEP

SOURCES = ('table','mean','confidence','generic')


def combine(prior):
    return {k:dict(mean=prior[m]['mean'],P=prior[c]['P'])
            for k,m,c in (('table','broad','broad'),('mean','broad','cold'),
                          ('confidence','cold','broad'),('generic','cold','cold'))}


def probabilities(logp):
    w = np.exp(logp-np.max(logp))
    return w/w.sum()


class Evidence:
    def __init__(self,prior):
        self.models = {k:Response(p,'ordinary') for k,p in combine(prior).items()}
        self.logp = np.zeros(len(self.models))
        self.n = 0

    def observe(self,taps,y):
        if not np.any(taps):
            return
        x = self.models['table'].features(taps)
        for i,model in enumerate(self.models.values()):
            residual = (y-x@model.w)/STEP
            cov = np.eye(3)+x@model.p@x.T
            self.logp[i] -= .5*(np.linalg.slogdet(cov)[1]+residual@np.linalg.solve(cov,residual))
            model.update(taps,y)
        self.n += 1

    def weights(self):
        w = np.stack([m.w for m in self.models.values()])
        return dict(zip(SOURCES,w,strict=True),adaptive=probabilities(self.logp)@w,
                    reverse=probabilities(-self.logp)@w,uniform=w.mean(axis=0))
