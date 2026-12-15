"""CL235. Distinguish queueing from a changed body by encoder prediction errors."""
import numpy as np
from . import motion_steps as dynamics

UNIT = 2*np.pi/4096


def encoder(q):
    return UNIT*np.rint(q/UNIT)


def practice(q,r):
    models = []
    for h in (0,1):
        model = dynamics.Motion()
        model.update(encoder(q[:,h]),r)
        models.append(model)
    return models


def histories(ref,commands,limits):
    stride,lo,hi = limits[:,:5]
    current = ref
    path = [current]
    for step in commands[:,:5].transpose(1,0,2):
        current = np.clip(current+step*stride,lo,hi)
        path.append(current)
    normal = np.stack(path,axis=1)
    delayed = np.concatenate((normal[:,[0,0]],normal[:,:-2]),axis=1)
    return normal,delayed


def errors(models,q,ref,commands,limits):
    """One row per stroke. Each prediction uses the preceding two samples."""
    q = encoder(q[:,:6])
    flat = lambda x:x.reshape(-1,5)
    prev,now,observed = map(flat,(q[:,:-2],q[:,1:-1],q[:,2:]))
    costs = []
    for r in histories(ref,commands,limits):
        before,current,goal = map(flat,(r[:,:-2],r[:,1:-1],r[:,2:]))
        for h in (0,1):
            if models is None:
                cap = .045*(.70 if h else 1.)
                pred = now+np.clip(goal-now,-cap,cap)
            else:
                pred = models[h].step(prev,now,before,current,goal)
            costs.append(((pred-observed)**2).reshape(len(q),-1).sum(1))
    return np.stack(costs,axis=1)


def choose(costs):
    # Lead on weak only, and more on combined. Wait through command six.
    return np.array([0,4,0,6])[np.argmin(costs,axis=1)]
