"""Online inverse of visible free-flight segments. Inputs in metres and seconds."""
import numpy as np


def features(mean,t):
    length = np.linalg.norm(mean,axis=-1)*t
    return np.column_stack((np.ones(len(t)),t,t*t,length,mean,
                            mean*length[:,None],mean*t[:,None]))


def segment(track):
    # Use the earliest departure and terminate on an observed deflection.
    source = None
    delta,seconds = [],[]
    for tick,x in track:
        if x is None:
            continue
        x = np.array(x)
        if source is None:
            source = x
            start = tick
        else:
            if x[5]-prev[5]>.5 or x[4]*prev[4]<0:
                break
            if tick-start>=6:
                seconds.append((tick-start)/60)
                delta.append(x[:3]-source[:3])
        prev = x
    if not delta:
        return None
    t = np.asarray(seconds)
    return features(np.array(delta)/t[:,None],t),source[3:6]


class Memory:
    def __init__(self):
        self.xx = np.eye(13)*.01
        self.xy = np.zeros((13,3))
        self.n = 0

    def observe(self,x,v):
        # Identity in mean velocity before seeing any sample.
        self.xx += x.T@x/len(x)
        self.xy += x.T@(v-x[:,4:7])/len(x)
        self.n += 1

    def read(self):
        return np.linalg.solve(self.xx,self.xy)


def velocity(position,destination,horizon,coef):
    mean = (np.asarray(destination)-position)/horizon
    if coef is None:
        return mean
    if isinstance(coef,str) and coef=='gravity':
        return mean+[0.,0.,4.905*horizon]
    x = features(mean[None],np.array([horizon]))
    return mean+(x@coef)[0]


def goal(position,sign,coef):
    if isinstance(coef,str) and coef=='constant':
        return np.array([.6*sign,4.2,1.8])
    return velocity(position,[.32*sign,.68,.78],.65,coef)
