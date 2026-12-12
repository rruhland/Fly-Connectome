"""Public, incremental phase and body conditioned joint feedback.

Rows hold normalized observations, an empirical motor drive and one
binary outcome. The immutable tree and small recent log have the same
format. No teacher, match ID, simulation state or current score is used.
"""
from base64 import b64encode, b64decode
import numpy as np
from scipy.spatial import cKDTree

# Time remaining, crossing position and velocity, then joint position,
# one-tick velocity and target error. Camera estimate in metres, seconds.
SCALE = np.r_[1.3,.055,.045,.85,.8,1.1,np.full(5,.45),np.full(5,.12),np.full(5,.13)]
DIM = len(SCALE)


def query(optical,body):
    if optical is None or not .5<optical[0]<20:
        return None
    return np.concatenate((optical,body))/SCALE


def record(key,drive):
    return np.concatenate((key,drive)).astype('<f4')


def encode(samples,paid):
    a = np.empty((len(samples),DIM+6),dtype='<f4')
    a[:,:-1] = samples
    a[:,-1] = int(paid)
    return b64encode(a.tobytes()).decode('ascii')


def decode(text):
    return np.frombuffer(b64decode(text,validate=True),dtype='<f4').reshape(-1,DIM+6)


class Library:
    def __init__(self,rows):
        self.rows = np.asarray(rows,dtype='<f4')
        self.tree = cKDTree(self.rows[:,:DIM])

    def lookup(self,x,k):
        if not len(self.rows):
            return np.zeros(0),self.rows
        d,i = self.tree.query(x,k=min(k,len(self.rows)))
        return np.atleast_1d(d)**2,self.rows[np.atleast_1d(i)]


class PhaseMemory:
    def __init__(self,bank,log=()):
        self.bank = bank
        self.log = list(log)
        self.recent = np.empty((0,DIM+6),dtype='<f4')
        self.local = Library(np.vstack([decode(v) for v in log])) if log else None

    def learn(self,samples,paid):
        if not len(samples):
            return
        event = encode(samples,paid)
        self.log.append(event)
        self.recent = np.vstack((self.recent,decode(event)))

    def neighbors(self,x,k=64):
        ds,rows = self.bank.lookup(x,k)
        if self.local is not None:
            d,r = self.local.lookup(x,k)
            ds,rows = np.r_[ds,d],np.vstack((rows,r))
        if len(self.recent):
            d = self.recent[:,:DIM]-x
            ds,rows = np.r_[ds,np.einsum('ij,ij->i',d,d)],np.vstack((rows,self.recent))
        # Rebuilding a tree on restore must not change accumulation order.
        order = np.argsort(ds,kind='stable')[:k]
        return ds[order],rows[order].astype(float)

    def command(self,x,feedback,ordinary):
        if x is None:
            return ordinary
        dist,rows = self.neighbors(x)
        good = rows[:,-1]>0
        if good.sum()<6 or good.all():
            return ordinary
        weight = np.exp(-.5*dist)
        wins = weight[good].sum()
        losses = weight[~good].sum()
        if wins<.25 or losses<.08:
            return ordinary
        # Local affine fit on successful actions. Centering at the query
        # makes the intercept a predicted drive at the present phase.
        phi = np.column_stack((np.ones(good.sum()),rows[good,:DIM]-x))
        lhs = phi.T*weight[good]
        normal = lhs@phi
        normal.flat[::len(normal)+1] += .35
        normal[0,0] -= .35
        rhs = lhs@rows[good,DIM:DIM+5]
        drive = np.linalg.solve(normal,rhs)[0]
        target = np.clip(drive-feedback,-.8,.8)
        # Failures raise the local rate of correction. Repeated wins
        # lower it. Both classes need support near this observation.
        rate = (wins/(wins+1.))*(2*losses/(wins+2*losses+1.))
        u = ordinary.copy()
        u[:5] += rate*np.clip(target-u[:5],-.50,.50)
        return u
