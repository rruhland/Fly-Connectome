"""CL1947. Joint rates learned from realized movement, online inference from chosen motion."""
import numpy as np

KNOTS = np.arange(-9.,8.,1.5)


def design(n,h):
    if n<0 or not np.isfinite(h):
        raise ValueError("Finite horizon required")
    return np.exp(-.5*((np.arange(n)[:,None]-h-KNOTS)/1.07)**2)/1.78


def fit(tapes):
    x = np.concatenate([design(len(y),h) for h,y in tapes])
    y = np.concatenate([y for h,y in tapes])
    return np.linalg.solve(x.T@x+.16*np.eye(len(KNOTS)),x.T@y)


def rates(x,h,models):
    commands = np.repeat(x[None],len(models),axis=0)
    a = commands[:,:,2:].reshape(len(models),len(x),3,11)
    a[:] = 0.
    a[:,:,:,0] = design(len(x),h)@models
    a[:,:,:,2] = 2.4
    a[:,:,:,3] = -2.56
    return commands


def lesson(issued,encoders,bank):
    if issued.shape!=(8,3) or encoders.shape!=(8,3) or not np.isfinite(encoders).all():
        raise ValueError("Need seven decisions, starting targets and eight reads")
    if not np.array_equal(np.rint(encoders),encoders):
        raise ValueError("Use only encoder counts")
    du = np.diff(issued,axis=0)
    delta = encoders[1:]-encoders[0]
    pos = np.maximum(du,0.)
    opening = pos*(np.cumsum(du<0,axis=0)==0)
    pulses = np.stack([du-pos,pos-opening,opening])
    # Interpolated step response in branch order (negative, later positive, initial positive).
    pred = np.zeros((len(bank),7,3))
    for k in range(7):
        kernel = .04*bank[:,:,:,k]
        if k:
            kernel += .96*bank[:,:,:,k-1]
        pred[:,k:] += np.einsum("bsa,sta->bta",kernel,pulses[:,:7-k])
    return np.abs(pred-delta).mean((1,2))


def decide(error):
    if error is None:
        return 0
    return int(min(error[4:])<min(error[:4]))
