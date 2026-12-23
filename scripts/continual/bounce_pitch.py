"""Adapt the common pitch component to the last observed early joint response."""
import numpy as np

PITCH = slice(1,4)


def response(exchanges,active):
    """Signed degrees travelled by ~100 ms into the first sizeable pitch target.

    Use the acknowledged goal relative to the pre-stroke command. Measure from
    the corresponding encoder sample, so static droop isn't counted as motion.
    Return None when a short or interrupted trial supplies no usable evidence.
    """
    if active is None:
        return None
    baseline = None
    for i,row in enumerate(exchanges):
        if row["sampled"]<active:
            continue
        if baseline is None:
            baseline = np.asarray(row["ref"][PITCH])
        if not row["wrote"]:
            continue
        target = np.sum(np.asarray(row["issued"][PITCH])-baseline)
        if abs(target)<np.deg2rad(1.):
            continue
        q = np.asarray(row["q"][PITCH])
        for later in exchanges[i+1:]:
            dt = later["sampled"]-row["sampled"]
            if dt<.083:
                continue
            if dt>.117:
                return None
            dq = np.asarray(later["q"][PITCH])-q
            if not np.isfinite(dq).all() or np.max(abs(dq))>np.deg2rad(5.):
                return None
            return float(np.rad2deg(np.sum(dq))*np.sign(target))
        return None
    return None


def strength(travel):
    # Below a fraction of a degree, retain full travel for sluggish axes.
    if travel is None:
        return None
    return float(np.clip((travel-.65)/.8,0.,1.))


def project(action,offset,stride,weight):
    """Softly flatten the requested face tilt, preserving differential motion.

    The three parallel axes contribute equally to face pitch in the local
    model. The minimum-norm correction splits the excess equally in radians.
    The caller still enforces per-exchange, position and local limits.
    """
    if not np.isfinite(weight) or not 0.<=weight<=1.:
        raise ValueError("Invalid pitch weight")
    if not weight:
        return action
    request = action.copy()
    angle = np.sum((offset+stride*action)[PITCH])
    scale = np.deg2rad(3.)
    correction = weight*(scale*np.tanh(angle/scale)-angle)/3.
    request[PITCH] += correction/stride[PITCH]
    return request
