"""CL185. Predict a scheduled encoder reading using commands only up to the deadline."""
import numpy as np
from scipy.spatial import cKDTree


def features(q,ref,u,t,limits):
    stride,lo,hi = limits[:,:5]
    assert np.min(t)>0 and np.max(t)<=u.shape[1]
    rows = np.arange(len(q))
    command = ref.copy()
    caps = np.array([.03,.045,.06])[:,None,None]
    tracked = np.broadcast_to(q,(len(caps),*q.shape)).copy()
    path = [ref]
    for j in range(int(np.max(t))):
        use = (j<t)[:,None]
        command = np.where(use,np.clip(command+u[:,j]*stride,lo,hi),command)
        tracked += np.where(use,np.clip(command-tracked,-caps,caps),0.)
        path.append(command)
    fixed = dict(reference=command[:,:2],signed=(q+np.clip(command-q,-.045*t[:,None],.045*t[:,None]))[:,:2],
                 capped=tracked[1,:,:2])
    path = np.stack(path,axis=1)
    steps = np.stack([path[rows,(t*k+2)//4]-q for k in range(1,5)],axis=1)
    # Reversal symmetry of pan makes unsigned path length useful for shoulder loading.
    shifts = np.concatenate((steps[:,:,:2].reshape(len(rows),8),command[:,2:4]-q[:,2:4],
                             tracked[0,:,:2]-tracked[1,:,:2],tracked[2,:,:2]-tracked[1,:,:2]),axis=1)
    x = np.column_stack((np.ones(len(q)),t/30,q[:,:4],(ref-q)[:,:4]*3,shifts,abs(shifts),
                         shifts[:,:8]*abs(shifts[:,:8]),shifts[:,6:8]*t[:,None]/30))
    return x,fixed


class Memory:
    def __init__(self,width):
        self.xx = .05*np.eye(width)
        self.xy = np.zeros((width,2))
        self.samples = []

    def update(self,x,baseline,observed):
        use = np.isfinite(observed).all(1)
        x = x[use]
        y = observed[use]-baseline[use]
        self.xx += x.T@x
        self.xy += x.T@y
        self.samples.append((x,y))

    def read(self,x,baseline,nearest=False):
        if nearest:
            history,correction = [np.concatenate(v) for v in zip(*self.samples)]
            return baseline+correction[cKDTree(history).query(x)[1]]
        return baseline+x@np.linalg.solve(self.xx,self.xy)
