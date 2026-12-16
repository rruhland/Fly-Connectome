"""CL318. One online regression for five servo responses across movement goals."""
import numpy as np

SCALE = .025
UNIT = 2*np.pi/4096


def encode(q):
    return UNIT*np.rint(np.asarray(q)/UNIT)


def features(q,velocity,r,previous,step,local):
    v = velocity/SCALE
    lag = (r-q)/SCALE
    delta = step/SCALE
    gap = lag+delta
    error = gap-v
    # Odd functions transform consistently when joint coordinates are inverted.
    common = np.column_stack((v,lag,delta,previous/SCALE,np.tanh(error),np.tanh(error*.25),
                   np.tanh(gap),np.tanh(lag),np.tanh(v),v*abs(v),v*np.tanh(abs(gap))))
    extra = np.column_stack((np.ones(5),common))
    separate = (np.eye(5)[:,:,None]*extra[:,None,:]).reshape(5,-1)
    return separate if local else np.column_stack((common,.5*separate))


class Response:
    def __init__(self,local=False):
        self.local = local
        self.weights = None
        self.n = 0

    def predict(self,x):
        if self.weights is None:
            self.weights = np.zeros(x.shape[1])
            self.cov = np.eye(x.shape[1])*10.
        return np.clip(SCALE*(x@self.weights),-.08,.08)

    def observe(self,x,change):
        z = self.cov@x.T
        gain = np.linalg.solve(np.eye(5)+x@z,z.T).T
        self.weights += gain@(change/SCALE-x@self.weights)
        self.cov -= gain@z.T
        self.n += 1
