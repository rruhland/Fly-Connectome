"""CL533. Contiguous inverse history for the CL448 motor."""
import numpy as np
from .achieved_motion import Policy,H


class Compact(Policy):
    def reset(self):
        self.previous = None
        self.state = np.empty((3,5))
        self._buffer = np.empty((H,4,5))
        self.recent = self._buffer[:0]
        self._scratch = np.empty_like(self._buffer)
        self._age = np.arange(1,H+1)[:,None]

    def observe(self,q,ref,learn):
        q = np.array(q[:5],float)
        self.state[0] = ref[:5]
        self.state[1] = (q-self.state[0])/self.stride
        self.state[2] = 0. if self.previous is None else (q-self.previous)/self.stride
        self.previous = q
        n = len(self.recent)
        if not learn or not n:
            return
        a = self.recent[::-1]
        x = self._scratch[:n]
        x[:,0] = (q-a[:,0])/self.stride/self._age[:n]
        x[:,1] = self.state[2]
        x[:,2:] = a[:,1:3]
        self.gram[:n] += x@x.transpose(0,2,1)
        self.target[:n] += (x@a[:,3,:,None])[:,:,0]
        self.n += 5*n

    def record(self,u):
        if len(self.recent)==H:
            self._buffer[:-1] = self._buffer[1:]
        else:
            self.recent = self._buffer[:len(self.recent)+1]
        self.recent[-1,:3] = self.state
        self.recent[-1,3] = u[:5]

    @classmethod
    def from_prior(cls,model):
        if model.previous is not None or len(model.recent):
            raise ValueError('Install before the first observation')
        current = cls(model.stride.copy())
        current.gram,current.target = model.gram.copy(),model.target.copy()
        current.n = model.n
        return current
