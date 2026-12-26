"""Use previously learned response errors for visual memory retrieval."""
import numpy as np

from . import camera_future as vision


class Learner(vision.Learner):
    def __init__(self,weights,fit,revisit=False,coarse=False):
        self.fits = [vision.Fit(weights),vision.Fit(weights)]
        self.bank = np.array(fit['bank'])
        self.threshold = {n:fit[str(n)]['threshold'] for n in (2,5)}
        self.revisit,self.coarse = revisit,coarse
        super().__init__(weights)

    def start(self):
        self.signature = {}
        self.novel = False
        self.online = self.fits[0]
        super().start()

    def assess(self,history,n):
        u = np.array([row[1] for row in history[:n]])
        q = np.array([row[2] for row in history[:n+1]])
        if self.coarse:
            q = np.rint(q*10)/10
        du = np.diff(u,axis=0,prepend=np.zeros((1,3)))
        x = np.stack([np.vstack((np.zeros((j,3)),du[:n-j])) for j in range(n)],axis=-1)
        predicted = np.einsum('tij,bij->bti',x,self.bank[:,:,:n])
        return float(np.abs(predicted-np.diff(q,axis=0)).mean(axis=(1,2)).min())

    def observe(self,m):
        for n in ((2,5) if self.revisit else (2,)):
            if len(m.history)>n and n not in self.signature:
                if m.history[n][0]>m.read+1.e-8 or m.history[n-1][0]>=m.read:
                    raise ValueError('Cannot use future observations')
                error = self.assess(m.history,n)
                self.signature[n] = error
                self.novel = error>self.threshold[n]
                self.online = self.fits[int(self.novel)]
        pred,label = super().observe(m)
        if pred is not None:
            pred.update(signature=self.signature.copy(),novel=self.novel,mass=int(self.novel))
        return pred,label
