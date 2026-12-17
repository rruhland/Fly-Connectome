"""CL388. Episodic key-value memory with chosen-action reward only."""
import numpy as np


class Attention:
    def __init__(self,width,role='soft'):
        self.width = width
        self.role = role
        self.memory = []

    def choose(self,key):
        if not self.memory:
            return 0
        keys,actions,reward = map(np.asarray,zip(*self.memory))
        d2 = np.sum((key-keys)**2,axis=1)
        w = np.exp(-.5*d2)
        if self.role=='pooled':
            w.fill(1.)
        if self.role=='hard':
            w = (d2<=1.).astype(float)
        n = np.bincount(actions,w,minlength=self.width)
        y = np.bincount(actions,w*reward,minlength=self.width)
        return int(np.argmax((1+y)/(2+n)))

    def update(self,batch):
        if self.role=='last':
            self.memory.clear()
        for key,action,won in batch:
            if (self.role=='wins' and not won) or (self.role=='faults' and won):
                continue
            self.memory.append((key.copy(),action,int(not won if self.role=='reverse' else won)))
