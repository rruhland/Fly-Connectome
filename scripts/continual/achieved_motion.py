"""CL413. Hindsight body goals, fitted in a single streaming pass."""
import numpy as np

H = 32


class Policy:
    def __init__(self,stride):
        self.stride = np.asarray(stride)[:5]
        self.gram = np.tile(np.diag([8.,8.,32.,8.]),(H,1,1))
        self.target = self.gram[:,:,0].copy()
        self.n = 0
        self.reset()

    def reset(self):
        self.previous = None
        self.recent = []

    def observe(self,q,ref,learn):
        q,ref = np.array(q[:5]),np.array(ref[:5])
        velocity = np.zeros(5) if self.previous is None else q-self.previous
        self.previous = q
        self.state = np.stack((ref,(q-ref)/self.stride,velocity/self.stride))
        n = len(self.recent)
        if not n or not learn:
            return
        # Each earlier issued action acquires a new label at a different horizon.
        a = np.stack(self.recent[::-1])
        gap = (q-a[:,0])/self.stride/np.arange(1,n+1)[:,None]
        x = np.stack((gap,np.broadcast_to(velocity/self.stride,gap.shape),a[:,1],a[:,2]),axis=1)
        self.gram[:n] += x@x.transpose(0,2,1)
        self.target[:n] += (x@a[:,3,:,None])[:,:,0]
        self.n += 5*n

    def record(self,u):
        self.recent.append(np.vstack([self.state,u[:5]]))
        del self.recent[:-H]

    def read(self,goal,velocity,remaining):
        t = max(2.,min(H,float(remaining)))
        # Express the same terminal velocity at the nearest supported time.
        ref,tracking,v = self.state
        aim = goal+(t-remaining)*velocity
        x = np.stack(((aim-ref)/(self.stride*t),velocity/self.stride,tracking,v))
        j = int(t)-1
        coef = np.linalg.solve(self.gram[j],self.target[j])
        if t>j+1:
            coef += (t-j-1)*(np.linalg.solve(self.gram[j+1],self.target[j+1])-coef)
        return np.clip(coef@x,-.8,.8)
