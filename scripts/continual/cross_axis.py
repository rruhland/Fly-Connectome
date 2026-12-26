"""CL1191. Online joint response with optional regularized cross-axis filters."""
import numpy as np

STEP = 360/4096
FLOOR = (.025/STEP)**2


class Response:
    def __init__(self,initial,mode='coupled'):
        if mode not in ('ordinary','duplicate','coupled'):
            raise ValueError(mode)
        self.mode = mode
        n = 24 if mode=='ordinary' else 72
        self.p = np.eye(n)*FLOOR
        self.p[:24,:24] = initial['P']
        self.w = np.zeros(n)
        self.w[:24] = initial['mean']

    def features(self,taps):
        x = np.asarray(taps)
        assert x.shape==(3,8)
        rows = [x]
        if self.mode!='ordinary':
            rows.extend(x if self.mode=='duplicate' else np.roll(x,j,axis=0) for j in (1,2))
        return np.concatenate([(np.eye(3)[:,:,None]*r[:,None,:]).reshape(3,24) for r in rows],axis=1)

    def update(self,taps,delta):
        if not np.any(taps):
            return
        a = self.features(taps)
        gain = self.p@a.T
        gain = np.linalg.solve(np.eye(3)+a@gain,gain.T).T
        self.w += gain@(delta-a@self.w)
        self.p -= gain@(a@self.p)

    def predict(self,taps,reverse=False):
        x = self.features(taps)
        if reverse:
            x[:,24:] *= -1
        return x@self.w
