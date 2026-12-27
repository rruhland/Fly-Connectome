"""Recondition confidence in a previous body from the current small preparation."""
import numpy as np
from . import response_library as lib


def evidence(models,commands,measured):
    if commands.shape!=measured.shape or commands.ndim!=2 or commands.shape[1]!=3:
        raise ValueError("Expected simultaneous pitch changes and movement")
    if not np.isfinite([commands,measured]).all():
        raise ValueError("Incomplete preparation")
    active = np.flatnonzero(commands.any(axis=1))
    if not len(active):
        return np.ones(models.shape[:2])
    sl = slice(active[0],active[-1]+9)
    increments = np.einsum('nak,abk->nab',lib.window(commands),models)
    error = increments.cumsum(axis=0)[sl]-measured[sl,:,None]
    loss = .75*np.log1p(error**2/4.).sum(axis=0)
    return np.exp(-(loss-loss.min(axis=1,keepdims=True)))


class Prepared(lib.Library):
    def __init__(self,models,mode='full'):
        super().__init__(models)
        self.mode = mode
        self.preparation = None

    def start(self):
        super().start()
        if self.mode=='erase':
            self.posterior = None
            return
        # Same mixture of current, recent and earlier experience as CL1849.
        history = np.mean(self.bank,axis=0) if self.bank else self.uniform
        sources = np.stack((self.uniform,self.last,history))
        initial = np.array([.3,.4,.3])
        if self.mode=='single':
            initial = np.array([1.,0.,0.])
        elif self.mode=='last':
            initial = np.array([.3,.7,0.])
        elif self.mode not in ('independent','full'):
            raise ValueError("Unknown context control")
        w = evidence(self.models,*self.preparation)
        support = (sources*w).sum(axis=-1)
        prior = initial if self.mode=='independent' else initial*support.prod(axis=1)
        self.posterior = lib.normalize(prior)
        conditional = lib.normalize(sources*w)
        self.p = np.einsum('i,iab->ab',self.posterior,conditional)
