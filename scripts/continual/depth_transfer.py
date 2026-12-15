"""CL265. Predict fault, short and deep with a shared local count model."""
import numpy as np
from . import pose_recall as path

ROLES = ('original','online','frozen','independent','copies','clear','wins','faults',
         'global','nearest','permuted','cold')


def key(bank,j,f):
    e,_,_ = path.differences(bank,f)
    return np.r_[f/[.25,.20,.10,1.,1.,1.5],bank['normal'][j]/.25,bank['rate'][j]/.025,
                 e[j]/[.08,.08,.065,.12,.12,.12]]


def outcome(legal,target,goal):
    assert goal in (1,2) and (legal or not target)
    return (goal if target else 3-goal) if legal else 0


class Memory:
    def __init__(self,role):
        self.role = role
        self.count = np.ones((5,3))
        self.keys = [[] for _ in range(5)]
        self.labels = [[] for _ in range(5)]

    def write(self,x,j,value):
        self.keys[j].append(x.copy())
        self.labels[j].append(int(value))
        self.count[j,value] += 1

    def observe(self,x,j,goal,legal,target):
        if self.role in ('original','frozen') or self.role=='wins' and not legal or self.role=='faults' and legal:
            return
        self.write(x,j,outcome(legal,target,goal))

    def distribution(self,x):
        prior = self.count/self.count.sum(1,keepdims=True)
        if self.role=='global':
            return prior
        n = 1 if self.role=='nearest' else 5
        y = prior*3.
        for j in range(5):
            if self.keys[j]:
                cost = np.sum((np.array(self.keys[j])-x)**2,axis=1)
                ids = np.argsort(cost,kind='stable')[:n]
                y[j] += np.bincount(np.asarray(self.labels[j])[ids],minlength=3)
        return y/y.sum(1,keepdims=True)

    def choose(self,x,goal):
        if self.role=='original':
            return 0
        p = self.distribution(x)
        return int(np.argmax(2*p[:,goal]+p[:,3-goal]))
