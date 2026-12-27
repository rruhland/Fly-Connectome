"""CL1712. Predict joint carry-through conditional on no further target change."""
import numpy as np


class Remaining:
    """One multi-output recursive least-squares model per prediction interval.

    Calls alternate read(q) then write(u). The current reading becomes available
    before selecting a target. At read time all omitted increments are zero.
    """

    def __init__(self,impulse,mode='all'):
        if mode not in ('all','unexplained','holds'):
            raise ValueError('Unknown training mode')
        self.mode = mode
        w = np.array(impulse,float).reshape(3,8)
        if not np.isfinite(w).all():
            raise ValueError('Invalid response')
        self.models = []
        for h in (1,2,3):
            # Axis-major order within each time bin. The previous target
            # change has already contributed impulse index zero at this read.
            width = 3*(8+4+1+h)
            weights = np.zeros((width,3))
            for i in range(8):
                weights[3*i:3*i+3] = np.diag(w[:,i+1:i+1+h].sum(1))
            if mode!='unexplained':
                for i in range(h):
                    weights[39+3*i:42+3*i] = np.diag(w[:,:h-i].sum(1))
            self.models.append((weights,np.eye(width)*.45))
        self.reset()

    def reset(self):
        self.last = None
        self.target = np.zeros(3)
        self.du = np.zeros((8,3))
        self.dq = np.zeros((4,3))
        self.pending = []
        self.query = None

    @staticmethod
    def vector(a):
        v = np.array(a,float)
        if v.shape!=(3,) or not np.isfinite(v).all():
            raise ValueError('Expected three finite angles in degrees')
        return v

    def read(self,q,update=True):
        if self.query is not None:
            raise ValueError('Previous command missing')
        q = self.vector(q)
        if self.last is not None:
            self.dq[1:] = self.dq[:-1].copy()
            self.dq[0] = q-self.last
        self.last = q
        self.query = np.concatenate((self.du.ravel(),self.dq.ravel(),self.target-q))
        out = []
        for h,(w,p) in enumerate(self.models,1):
            if update and len(self.pending)>=h:
                past,old = self.pending[-h]
                writes = self.du[:h][::-1].ravel()
                if self.mode!='holds' or not writes.any():
                    x = np.concatenate((past,writes if self.mode=='all' else np.zeros_like(writes)))
                    a = p@x
                    gain = a/(1.+x@a)
                    w += np.outer(gain,q-old-x@w)
                    p -= np.outer(gain,a)
            out.append(self.query@w[:39])
        return np.stack(out)

    def write(self,u):
        if self.query is None:
            raise ValueError('Read before writing')
        v = self.vector(u)
        self.pending = self.pending[-2:]+[(self.query,self.last)]
        self.query = None
        self.du[1:] = self.du[:-1].copy()
        self.du[0] = v-self.target
        self.target = v
