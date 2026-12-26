"""Apply new lessons immediately and consolidate once into the selected fit."""
import numpy as np

from . import body_camera as body
from .camera_future import DIM,Fit


def errors(label):
    return np.abs(np.subtract(label['pred']['frozen'],label['target']))


class Memory(body.Learner):
    def __init__(self,weights,fit,scale,threshold,mode):
        if mode not in ('motion','visual','union','write'):
            raise ValueError('Unknown memory rule')
        self.mode,self.scale,self.cutoff = mode,np.array(scale),threshold
        self.commits = []
        super().__init__(weights,fit,revisit=True)

    def combine(self,choice):
        base = self.fits[int(choice)]
        active = Fit(self.prior)
        active.n = base.n+self.reset.n
        active.gram = base.gram+(self.reset.gram-8*np.eye(DIM))
        active.target = base.target+(self.reset.target-8*self.prior)
        return active

    def choice(self,save=False):
        if self.mode=='visual':
            return self.surprise
        if self.mode=='motion' or (self.mode=='write' and not save):
            return self.novel
        return self.novel or self.surprise

    def start(self):
        if hasattr(self,'reset') and self.reset.n:
            choice = self.choice(True)
            self.fits[int(choice)] = self.combine(choice)
            self.commits.append(dict(count=self.reset.n,bank=int(choice)))
        super().start()
        self.total = 0.
        self.surprise = False

    def observe(self,m):
        # Never expose an archived fit to this activation's updates.
        for n in (2,5):
            if len(m.history)>n and n not in self.signature:
                if m.history[n][0]>m.read+1.e-8 or m.history[n-1][0]>=m.read:
                    raise ValueError('Unavailable response')
                score = self.assess(m.history,n)
                self.signature[n] = score
                self.novel = score>self.threshold[n]
        self.online = self.combine(self.choice())
        pred,label = body.vision.Learner.observe(self,m)
        if label is not None:
            self.total += float(np.mean(errors(label)/self.scale))
            self.surprise = self.total>self.cutoff*self.reset.n
        if pred is not None:
            # Labels on this read arrive before the next forecast.
            self.online = self.combine(self.choice())
            due,x,entry = self.pending[-1]
            assert entry is pred and due>m.read
            pred['pred']['online'] = (np.array(pred['pred']['linear'])+x@self.online.weights()).tolist()
            pred.update(mass=int(self.choice()),n=self.online.n)
        return pred,label
