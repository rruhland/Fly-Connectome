"""CL155. Choose the policy at the public cue, learn from just the chosen policy."""
import numpy as np

RULE = 9
SCALE = np.array([.06,.065,.08,1.5,2.,2.])


def key(f):
    x = np.array(f,float)
    if x[0]<0:
        x[[0,3]] *= -1
    return x/SCALE


class Memory:
    def __init__(self, forecasts, labels):
        self.x = [key(f) for f in forecasts]
        self.y = [np.array(row,float) for row in labels]
        self.start = len(self.x)
        assert self.start==len(self.y)

    def reset(self):
        del self.x[self.start:]
        del self.y[self.start:]

    def predict(self,f,nearest=False):
        if not self.x:
            return RULE
        dist = np.sum((np.asarray(self.x)-key(f))**2,axis=1)
        if nearest:
            assert self.start==len(self.x)
            row = self.y[np.argmin(dist)]
            return RULE if row[RULE] or not row.any() else int(np.argmax(row))
        w = np.exp(-.5*dist)
        y = np.asarray(self.y)
        p = (.5+w@np.nan_to_num(y))/(1+w@np.isfinite(y))
        p[RULE] += .05
        return RULE if p[RULE]>=p.max() else int(np.argmax(p))

    def write(self,f,policy,won):
        row = np.full(RULE+1,np.nan)
        row[policy] = float(won)
        self.x.append(key(f))
        self.y.append(row)
