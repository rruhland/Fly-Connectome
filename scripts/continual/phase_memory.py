"""CL528. Learn a small-motion response from table play and identify time shift from issued motion."""
from pathlib import Path
import numpy as np

ROOT = Path('artifacts/cl528_phase_memory')
UNIT = 2*np.pi/4096
K = 6


def fit(points):
    blocks = []
    for angles,refs in points:
        q,r = np.rint(angles/UNIT),refs/UNIT
        d = np.diff(r,axis=0)
        x = np.stack([d[K-1-i:len(d)-i] for i in range(K)],-1)
        blocks.append((x,(q-r)[K:],(q-r)[:-K]))
    x,y,start = map(np.vstack,zip(*blocks))
    coeff,count = [],[]
    for j in range(5):
        size = np.abs(x[:,j]).max(1)
        m = (size<=12)&(size>1)&(np.abs(start[:,j])<8)
        count.append(int(m.sum()))
        z = x[m,j]
        coeff.append(np.linalg.solve(z.T@z+np.eye(K)*16,z.T@y[m,j]))
    return np.array(coeff),count


class Memory:
    """At 30 Hz there is a zero increment between each pair of writes."""
    def __init__(self,coeff):
        self.coeff = np.asarray(coeff)
        self.lag = np.column_stack((-np.ones(5),self.coeff[:,:-1]))-self.coeff
        self.d = np.zeros((5,K))
        self.xx,self.xy = 16.,0.

    def issue(self,step):
        self.d[:,2:] = self.d[:,:-2].copy()
        self.d[:,0] = np.rint(step/UNIT)

    @property
    def shift(self):
        return min(1.,max(0.,self.xy/self.xx))

    def pair(self,late):
        x = self.d
        if late:
            x = np.roll(x,1,axis=1)
        return (x*self.coeff).sum(1),(x*self.lag).sum(1)

    def observe(self,error,late=False):
        mean,diff = self.pair(late)
        innovation = error-mean-self.shift*diff
        self.xx += diff@diff
        self.xy += diff@(error-mean)
        return innovation

    def predict(self,ref,learn=True):
        mean,diff = self.pair(True)
        z = mean+self.shift*diff if learn else mean
        return ref+UNIT*z
