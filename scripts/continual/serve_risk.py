"""CL252. Online decision to intervene based solely on earlier default outcomes."""
import numpy as np


class Risk:
    def __init__(self,mode):
        self.mode = mode
        self.rows = []
        self.faults = []

    def features(self,packet,forecast,q):
        return np.array(packet if self.mode=='packet' else np.r_[forecast,q[:5]],float)

    def add(self,x,legal):
        self.rows.append(x.copy())
        self.faults.append(not legal)

    def decide(self,x):
        n = 1 if self.mode=='nearest' else 5
        if len(self.rows)<n:
            return False,[],0
        data = np.stack(self.rows)
        scale = np.std(data,axis=0)
        if self.mode!='packet':
            scale[6:] = np.linalg.norm(scale[6:])
        dist = np.sum(((x-data)/np.maximum(scale,1.e-6))**2,axis=1)
        ids = np.argsort(dist,kind='stable')[:n]
        faults = int(np.sum(np.asarray(self.faults)[ids]))
        return bool(2*faults>n),ids.tolist(),faults
