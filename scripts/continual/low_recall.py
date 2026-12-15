"""CL221. Direct recall at the first paid optical cue, no simulation."""
import numpy as np

FEATURES = [0,1,3,4,5]
SCALE = [.06,.06,1.,1.,1.]


def eligible(f):
    return abs(f[0])>=.22 and f[1]<=1.


def distance(f,features):
    return np.sum(((features[...,FEATURES]-f[FEATURES])/SCALE)**2,axis=-1)


def moves(skill,clock,ref,limits):
    stride,lo,hi = limits[:,:5]
    position = ref[:5].copy()
    for j in range(46):
        goal = skill['pose']+np.clip(j+3.-clock,-6.,3.)*skill['rate']
        command = np.clip((np.clip(goal,lo,hi)-position)/stride,-.8,.8)
        position = np.clip(position+stride*command,lo,hi)
        yield command


def program(skill,cue,ref,limits,retime=True):
    clock = skill['clock']
    if retime:
        clock += 60*(cue[2]-skill['cue'][2])
    return np.stack(list(moves(skill,clock,ref,limits)))


class Recall:
    def __init__(self,skills):
        self.features = np.stack([s['feature'] for s in skills])
        self.history = []

    def rank(self,f):
        if not eligible(f):
            return []
        same = np.flatnonzero(self.features[:,0]*f[0]>0)
        score = -distance(f,self.features)
        for i,previous,outcome in self.history:
            score[i] += 2*outcome*np.exp(-distance(f,previous)/2.)
        return same[np.argsort(-score[same],kind='stable')].tolist()

    def observe(self,f,k,legal):
        self.history.append((k,f.copy(),1 if legal else -1))
