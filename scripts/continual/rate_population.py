"""CL401. Explore learned cross-channel rate mixing without changing the plant."""
from itertools import combinations
import numpy as np
from .active_revision import SCALE

AXES = tuple(combinations(range(5),2))
STEP = .055
COUNT = len(AXES)+1


def maps():
    identity = np.eye(5)
    result = [identity]
    for i,j in AXES:
        for s in (1,-1):
            m = identity.copy()
            m[i,i] = m[j,j] = np.cos(STEP)
            m[i,j] = -s*np.sin(STEP)
            m[j,i] = s*np.sin(STEP)
            result.append(m)
    return np.stack([*result,(1.+STEP)*identity,(1.-STEP)*identity])


def proposals(rates):
    return np.clip(rates@maps().transpose(0,2,1),-.8,.8)


def choose(memory,query,kind):
    if not memory or kind=='keep':
        return 0
    if kind=='recent':
        memory = memory[-1:]
    features,feedback,selected = zip(*memory)
    d = (np.array(features)-query)/SCALE
    logw = -.5*np.sum(d*d,axis=1)
    w = np.ones(len(d)) if kind=='constant' else np.exp(logw-logw.max())
    reward = np.array(feedback,float)
    if kind=='benefit':
        improvement = w@(reward-reward[:,0:1])
        return int(improvement.argmax())
    effects = reward[:,1::2]-reward[:,2::2]
    if kind=='sparse':
        effects = np.where(np.arange(COUNT)==np.array(selected)[:,None],effects,0.)
    v = w@effects
    if kind=='reverse':
        v = -v
    if not v.any():
        return 0
    i = int(abs(v).argmax())
    return 1+2*i+int(v[i]<0.)
