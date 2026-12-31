"""CL1992. Continuous optical displacement of the active pitch equilibrium."""
import numpy as np

WIDTH = 6
DIM = WIDTH*3+4
SCALES = np.array([2.1,1.3,1.2,1.4,1.1,1.1])


def scales(state):
    level,slope,timing,trust = np.asarray(state).T
    return np.column_stack([np.ones_like(level),trust*(level-.65)/.05,
                            trust*slope/.04,trust*timing]).clip(-2.5,2.5)


def initialize():
    prior = np.zeros(DIM)
    prior[:-4].reshape(3,WIDTH)[:,0] = -12./SCALES[0]
    prior[-4:] = [0.,3.,1.2,0.]
    return prior


def target(parameters, signs, state):
    """Batch of continuous corrections in pitch counts, with no phase input."""
    x = np.asarray(parameters).reshape(-1,DIM)
    context = scales(state)
    gain = np.sum(context*x[:,-4:]*.6,axis=1)
    strength = 1./(1.+np.exp(-gain.clip(-9.,9.)))
    tilt,offset,drift = signs.T
    raw = np.column_stack([tilt,abs(tilt),drift,offset,tilt*context[:,3],abs(offset)])
    w = x[:,:-4].reshape(-1,3,WIDTH)*SCALES
    return np.sum(w*raw[:,None,:],axis=2)*strength[:,None]
