"""CL293. Local evidence of the outcome of reusing a joint readout."""
import numpy as np

ROLES = ('online','first','frozen','reset','cold','flight','global','rank','shuffle','wins','faults',
         'wins_all','faults_all','other','last')


class Memory:
    def __init__(self,role):
        self.role = role
        self.rank = np.ones((5,2))
        self.samples = {}
        self.shuffle = np.random.default_rng(293)

    def key(self,f,q):
        if self.role=='global':
            return np.zeros(1)
        x = np.asarray(f)[[0,1,3,4,5]]/[.08,.065,1.,.95,1.]
        return x if self.role=='flight' else np.r_[x,np.asarray(q)[:5]/.5]

    def write(self,key,j,rank,award,practice=False):
        if practice:
            if self.role=='cold':
                return
            self.rank[rank,int(award)] += 1
        elif self.role in ('first','frozen','reset','last'):
            return
        if (self.role.startswith('wins') and not award or self.role.startswith('faults') and award):
            if not practice or self.role.endswith('_all'):
                return
        self.samples.setdefault(j,[]).append((key,float(award)))

    def practice(self,key,ids,y):
        labels = self.shuffle.permutation(ids) if self.role=='shuffle' else ids
        for k,(j,award) in enumerate(zip(labels,y,strict=True)):
            self.write(key,j,k,award,True)

    def select(self,key,ids):
        if self.role=='first':
            return 0
        if self.role=='last':
            for k,j in enumerate(ids):
                prior = self.samples.get(j)
                if not prior or prior[-1][1]:
                    return k
            return 0
        p = self.rank[:,1]/self.rank.sum(1)
        if self.role!='rank':
            for k,j in enumerate(ids):
                samples = self.samples.get(j)
                if samples:
                    x,y = zip(*samples,strict=True)
                    w = np.exp(-.5*np.sum((np.asarray(x)-key)**2,axis=1))
                    p[k] = (2*p[k]+w@y)/(2+w.sum())
        return int(p.argmax())
