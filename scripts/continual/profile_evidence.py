"""CL1356. Compare shared and independent arm responses by predictive likelihood."""
from copy import deepcopy
import numpy as np
from . import infer_body
from .cross_axis import STEP


class Response:
    """Sequential posterior of the response to increments of the joint reference."""
    def __init__(self,prior):
        self.w = np.array(prior['mean'],float)
        self.cov = np.array(prior['P'],float)*STEP**2
        self.reset()

    def reset(self):
        self.commands = np.zeros((3,8))
        self.last = np.zeros(3)
        self.q = None
        self.score = 0.

    def tick(self,u,q):
        u,q = np.asarray(u,float),np.asarray(q,float)
        if u.shape!=(3,) or q.shape!=(3,) or not np.isfinite([u,q]).all():
            raise ValueError('Expected three finite angles and requests')
        if self.q is not None:
            diff = q-self.q-self.x@self.w
            gain = self.cov@self.x.T
            noise = np.eye(3)*(2*STEP)**2
            s = noise+self.x@gain
            z = np.linalg.solve(s,diff)
            self.score -= .5*(np.linalg.slogdet(s)[1]+diff@z)
            self.w += gain@z
            self.cov -= gain@np.linalg.solve(s,gain.T)
        self.commands[:,1:] = self.commands[:,:-1].copy()
        self.commands[:,0] = u-self.last
        self.x = (np.eye(3)[:,:,None]*self.commands[:,None,:]).reshape(3,24)
        self.q,self.last = q.copy(),u.copy()
        return self.x@self.w


class Memory(infer_body.Memory):
    def __init__(self,prior):
        super().__init__(prior)
        self.responses = []

    def begin(self):
        super().begin()
        self.work = [Response(self.prior),*map(deepcopy,self.responses)]
        for m in self.work:
            m.reset()

    def tick(self,u,q):
        for m in self.work:
            m.tick(u,q)
        return super().tick(u,q)

    def finish(self):
        score = np.array([m.score for m in self.work])
        score[1:] -= np.log(max(1,len(self.responses)))
        self.evidence = (score-score[0]).tolist()
        index = int(score.argmax())
        if index:
            self.responses[index-1] = self.work[index]
            self.archive[index-1] = self.live[index+1]
            return index-1
        if len(self.archive)<4:
            self.responses.append(self.work[0])
            self.archive.append(self.live[0])
            return len(self.archive)-1
        return None
