"""CL390. Learn the response to self-generated command variants, in encoder counts."""
import numpy as np


def variants():
    for element in np.eye(25).reshape(25,5,5):
        for sign in (-1,1):
            yield np.eye(5)+sign*.20*element


def key(counts):
    q = np.asarray(counts,dtype=float)
    return (q[1:33]-q[0]).reshape(-1)


class Dictionary:
    def __init__(self,original,examples):
        self.base = key(original)
        responses = np.stack([key(x) for x in examples])
        # Pair the changes with opposite signs. One unit of the inferred code
        # corresponds to mixing a fifth of a command into an output joint.
        self.code = .5*(responses[1::2]-responses[0::2])
        self.decoder = np.linalg.solve(self.code@self.code.T+np.eye(25),self.code)

    def read(self,counts):
        return np.eye(5)+.20*(self.decoder@(key(counts)-self.base)).reshape(5,5)


def polar(m):
    u,_,vt = np.linalg.svd(m)
    return u@vt
