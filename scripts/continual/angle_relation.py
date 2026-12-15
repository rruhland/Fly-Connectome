"""CL287. Infer a common relationship between visual changes and motor effects."""
import numpy as np

BASE = np.repeat([0.,-1.,1.],8)
SLOPE = np.tile([.5,1.,1.5,2.,-.5,-1.,-1.5,-2.],3)


class Relation:
    def __init__(self,practice,role,step):
        self.practice = practice
        self.role = role
        self.step = step
        self.anchor = None
        self.prob = np.full(len(BASE),1./len(BASE))

    def features(self,key):
        if self.anchor is None or self.role=='global':
            return BASE
        return np.clip(BASE+SLOPE*((key-self.anchor)/self.step),-1.,1.)

    def calibrate(self,images,f,y,slots):
        if self.role=='designed':
            assert 0 in slots
            self.anchor = float(np.mean(images[:4,0]))
            return
        values = images[:4,slots].ravel()
        if self.role=='shuffle':
            values = np.random.default_rng(281).permutation(values)
        for v,forecast,outcome in zip(values,np.repeat(f[:4],len(slots),axis=0),
                                      y[:4,slots].ravel(),strict=True):
            self.observe(v,forecast,0,int(outcome),True)

    def choose(self,key):
        if not np.isfinite(key):
            return 0
        effect = ((self.anchor-key)/self.step if self.role=='designed'
                  else self.prob@self.features(key))
        return 1 if effect>.5 else 2 if effect<-.5 else 0

    def observe(self,key,f,action,award,prior=False):
        if (not np.isfinite(key) or self.role=='designed' or
            not prior and self.role in ('freeze','reset') or
            self.role.startswith('wins') and not award and (not prior or self.role=='wins_all') or
            self.role.startswith('faults') and award and (not prior or self.role=='faults_all')):
            return
        if self.anchor is None:
            self.anchor = key
        effect = self.features(key)
        p = self.practice.predict(f,self.role)[action,:,award+1]
        self.prob *= (1.-abs(effect))*p[0]+abs(effect)*np.where(effect<0,p[1],p[2])
        self.prob /= self.prob.sum()

    def write(self,key,f,action,award):
        self.observe(key,f,action,award)
