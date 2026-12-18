"""CL437. Transfer causal response filters while observing irregular feedback."""
import numpy as np

K = 9
UNIT = 2*np.pi/4096
KEYS = ('hold','instant','table','pooled','cold','joint','whole','rotated')


def taps(commands):
    return np.stack([np.pad(commands,((i,0),(0,0)))[:len(commands)] for i in range(K)],axis=2)


def fit(points):
    gram = np.zeros((5,K,K))
    target = np.zeros((5,K))
    for q,ref in points:
        x = taps(np.diff(ref,axis=0)/UNIT).transpose(1,0,2)
        y = np.diff(np.rint(q/UNIT),axis=0).T
        gram += x.transpose(0,2,1)@x
        target += (x.transpose(0,2,1)@y[:,:,None])[:,:,0]
    table = np.linalg.solve(gram+np.eye(K),target[:,:,None])[:,:,0]
    pooled = np.linalg.solve(gram.sum(0)+np.eye(K),target.sum(0))
    return table,pooled


class Observer:
    def __init__(self,table,pooled):
        self.table,self.pooled = table,pooled
        self.x = np.zeros((5,K))
        self.integral = np.zeros_like(self.x)
        self.precision = np.tile(np.eye(K)/4,(5,1,1))
        self.cold = np.zeros_like(self.x)
        self.cost = np.ones((5,3))
        self.last = None

    def advance(self,delta):
        self.x[:,1:] = self.x[:,:-1].copy()
        self.x[:,0] = delta/UNIT
        self.integral += self.x

    def predict(self):
        x = self.integral
        y = np.column_stack([(x*self.table).sum(1),x@self.pooled,(x*self.cold).sum(1)])
        def mix(cost):
            weight = 1/(.25+cost)
            return (weight*y).sum(1)/weight.sum(-1)
        pred = np.column_stack((np.zeros(5),x[:,0],y,mix(self.cost),mix(self.cost.mean(0)),
                                (x*np.roll(self.table,1,axis=0)).sum(1)))
        return dict(zip(KEYS,self.last+UNIT*pred.T))

    def observe(self,q):
        if self.last is not None:
            x = self.integral
            y = (q-self.last)/UNIT
            # Score the competing memories before updating the local map.
            error = y[:,None]-np.column_stack([(x*self.table).sum(1),x@self.pooled,(x*self.cold).sum(1)])
            self.cost = .8*self.cost+.2*error**2
            v = (self.precision@x[:,:,None])[:,:,0]
            gain = v/(1+(v*x).sum(1,keepdims=True))
            self.cold += gain*error[:,2,None]
            self.precision -= gain[:,:,None]*v[:,None,:]
        self.last = q.copy()
        self.integral.fill(0)
