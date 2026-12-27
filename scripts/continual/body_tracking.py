"""Stream causal tracking commands from posterior response estimates."""
import numpy as np

from . import ready_posterior as prior,response_shape_play as shape
from .relative_inverse import bounded


class Tracker:
    def __init__(self,library,goal,role='full'):
        self.role = role
        self.goal = goal
        mode = role if role in ('erase','single','last') else 'full'
        self.model = prior.Prepared(library,mode)
        self.average = library.mean(0)

    def reset(self,prepared):
        self.model.preparation = prepared
        self.model.start()
        self.reference = np.zeros(3)
        self.position = np.zeros(3)
        self.recent = np.zeros((3,3))
        self.previous = np.zeros(3)
        self.opening = self.response()

    def response(self):
        return np.einsum('ab,abk->ak',self.model.p,self.model.models)

    def act(self,q,request):
        # Receive the last outcome before computing this write. Leave a free
        # column for the actual issued rate and reconstruct its pending estimate.
        self.model.step(q,np.zeros(3))
        if self.role=='bare':
            v = request
        else:
            actual = (self.average if self.role=='fixed' else
                      self.opening if self.role=='frozen' else self.response())
            delta = shape.design(self.goal,actual)
            x = np.vstack([self.recent,request])
            v = request+np.sum(delta*np.diff(x,axis=0)[::-1].T,axis=1)
            v += .10*(self.reference-self.position)
        step = bounded(v,self.position,self.previous,np.zeros(3),4)
        self.model.x[:,0] = step
        self.model.pred = np.einsum('jab,jb->ja',self.model.models,self.model.x)
        self.reference += request
        self.position += step
        self.previous = step
        self.recent[:-1] = self.recent[1:].copy()
        self.recent[-1] = request
        return step

    def end(self,q):
        self.model.step(q)
