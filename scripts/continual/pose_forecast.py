"""CL1261. Forecast the encoder pitch that will actually follow an action."""
import numpy as np


class Fit:
    def __init__(self,prior=None):
        self.gram = np.eye(18)*8
        self.rhs = np.zeros(18) if prior is None else 8*np.asarray(prior)
        self.n = 0

    def weights(self):
        return np.linalg.solve(self.gram,self.rhs)

    def learn(self,x,r):
        self.gram += np.outer(x,x)
        self.rhs += x*r
        self.n += 1


def features(note,position,old,command,last,origin,alpha,count):
    h = note['h']
    w = np.asarray(note['weights'])
    gain = w@np.clip(h-np.arange(8),0,1)
    after = float(gain@(command-old))
    neutral = note['pending'][0]+after
    q = float(sum(position-origin))
    lag = sum(old-position)
    delta = sum(command-old)
    rise = sum(position-last)
    z = (h-4.)/2.
    x = np.array([1.,z,z*z,q/3.,lag/2.,delta/2.,rise/2.,sum(origin)/4.,note['aim']/3.,
                  note['demand']/.2,neutral/3.,alpha,float(count>=2),after/2.,
                  z*rise,z*delta,z*lag,z*alpha])
    return x,neutral


class Stream:
    def __init__(self,prior):
        self.prior = np.array(prior)
        self.online = Fit(prior)
        self.cold = Fit()

    def start(self,origin):
        self.origin = np.asarray(origin)
        self.old = self.origin
        self.last = None
        self.pending = []
        self.reset = Fit(self.prior)
        self.i = -1

    def update(self,q):
        self.i += 1
        delivered = []
        open_ = []
        for at,x,row in self.pending:
            if at>self.i:
                open_.append((at,x,row))
                continue
            assert 0<=self.i-at<=1
            value = float(sum(q+(self.last-q)*(self.i-at)-self.origin))
            for model in (self.cold,self.online,self.reset):
                model.learn(x,value-row['pred']['hold'])
            delivered.append(dict(row,target=value,at=at,learned=self.i))
        self.pending = open_
        return delivered

    def observe(self,position,command,note,blend,count,y):
        q = np.asarray(position)
        u = np.asarray(command)
        delivered = self.update(q)
        if note and 2<=note['h']<=6 and self.last is not None:
            alpha = blend['alpha'] if blend else 0.
            x,h = features(note,q,self.old,u,self.last,self.origin,alpha,count)
            pred = dict(current=float(sum(q-self.origin)),aim=note['aim'],hold=h,frozen=float(h+x@self.prior))
            for k in ('cold','online','reset'):
                pred[k] = float(h+x@getattr(self,k).weights())
            row = dict(i=self.i,seen=self.online.n,pred=pred,y=y,near=y is not None and abs(y)>.03)
            self.pending.append((self.i+note['h'],x,row))
        self.old,self.last = u,q
        return delivered
