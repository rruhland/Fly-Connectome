"""CL1411. Infer what part of a visual correction is likely to persist."""
import numpy as np

# Standard deviations in degrees, common / view-local / transient.
SOURCES = ((3.4,.6,1.4),(.8,3.3,1.4),(.8,.6,3.6))
WINDOW = 24


def infer(entries,anchor):
    """Posterior prediction for a public startup estimate, before a drop.

    Entries contain the wrist-based preparation estimate at an earlier
    release and the corresponding measured correction in the same frame.
    """
    if not entries:
        return anchor,[1/3]*3
    x,y = np.asarray(entries[-WINDOW:],float).T
    residual = y-x
    # Similarity in the learned tilt coordinate, invariant to camera scale.
    def similarity(delta):
        return np.exp(-.5*(delta/2.)**2)
    gram = similarity(x[:,None]-x)
    link = similarity(anchor-x)
    weights,offset = [],[]
    for common,local,noise in SOURCES:
        cov = common**2+local**2*gram+noise**2*np.eye(len(x))
        solution = np.linalg.solve(cov,residual)
        weights.append(-.5*(np.linalg.slogdet(cov)[1]+residual@solution))
        offset.append((common**2+local**2*link)@solution)
    p = np.exp(weights-np.max(weights))
    p /= p.sum()
    return float(anchor+p@offset),p.tolist()


class Memory:
    def __init__(self):
        self.entries = []

    def read(self,anchor):
        return infer(self.entries,anchor)

    def learn(self,anchor,lesson,observed,origin):
        if lesson['adjusted'] is None:
            return
        pitch = sum(origin) if observed is None else observed
        self.entries.append((anchor,lesson['adjusted']-pitch))
        self.entries = self.entries[-WINDOW:]
