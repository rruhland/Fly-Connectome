"""CL383. Estimate the advantage of a recalled source over others at the same cue."""
import numpy as np


class Reliability:
    def __init__(self,size=103):
        self.a = np.eye(size)*2.
        self.b = np.zeros(size)
        self.n = 0

    def observe(self,sources,chosen,legal):
        # Uniform random assignment is essential for this centered update.
        x = np.zeros_like(self.b)
        x[sources] = -1./len(sources)
        x[sources[chosen]] += 1.
        self.a += np.outer(x,x)
        self.b += x*(1. if legal else -1.)
        self.n += 1

    def read(self):
        return np.linalg.solve(self.a,self.b)


def weights(scores):
    w = np.exp(2.*(scores-np.max(scores)))
    return w/w.sum()


def command(u,scores):
    """u is the current per-source command, or a batch of such cycles."""
    center = np.median(u,axis=0)
    change = np.tensordot(weights(scores)-1./len(scores),u,axes=1)
    return np.clip(center+change,-.8,.8)
