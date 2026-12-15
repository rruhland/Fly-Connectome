"""CL246. Forecast action effects from nominal practice. Learn from chosen awards."""
import numpy as np

STEPS = np.array([0,-1,1])
PRACTICE = np.array([0,-1,1,-2,2])
EFFECT = STEPS[:,None]+STEPS
INDEX = np.argmax(EFFECT[...,None]==PRACTICE,axis=2)


class Practice:
    def __init__(self,forecast,award):
        self.scale = np.maximum(np.std(forecast,axis=0),1.e-6)
        self.forecast = forecast
        self.count = (award[:,:,None]==np.arange(-1,2)).astype(float)
        self.global_prob = (self.count.sum(0)+.5)/(len(forecast)+1.5)

    def predict(self,x,mode):
        if mode=='cold':
            p = .6*.5**np.abs(EFFECT)
            side = np.sign(EFFECT)
            table = np.stack((.5*p*(1-side),1-p,.5*p*(1+side)),axis=-1)
            return .9*table+.1/3.
        if mode=='pooled':
            return self.global_prob[INDEX]
        d = np.sum(((x-self.forecast)/self.scale)**2,axis=1)
        neighbors = np.argsort(d,kind='stable')[:16]
        counts = self.count[neighbors].sum(0)+4*self.global_prob+.5
        return (counts/counts.sum(1,keepdims=True))[INDEX]


class Memory:
    def __init__(self,practice,mode):
        self.practice = practice
        self.mode = mode
        self.prob = np.full(3,1/3.)
        self.move = 0

    def choose(self,x):
        distribution = self.practice.predict(x,self.mode)
        a = int(np.argmax((1.-distribution[:,:,1])@self.prob))
        if self.mode=='stay':
            a = self.move
        if self.mode=='zero':
            a = 0
        return a,distribution[a]

    def observe(self,results):
        """All decisions in this batch preceded all of these observations."""
        if self.mode in ('frozen','zero'):
            return
        for table,side in results:
            if self.mode=='stay':
                if side==0:
                    self.move = (self.move+1)%3
                continue
            if (self.mode=='wins' and side==0) or (self.mode=='faults' and side!=0):
                continue
            evidence = table[:,int(side)+1]
            if self.mode=='binary' and side:
                evidence = 1.-table[:,1]
            if self.mode=='last':
                self.prob.fill(1/3.)
            self.prob *= evidence
            self.prob /= self.prob.sum()
        self.prob = .95*self.prob+.05/3.
