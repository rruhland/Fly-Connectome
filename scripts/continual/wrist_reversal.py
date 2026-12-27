"""CL1828. A monotone time change of the learned CL1820 rate field."""
import numpy as np

from .context_reuse import CENTERS, SHAPE

SIZE = (3, 4, 4)
PIVOTS = (1., 7., 13.)


def features(frames, origin, body, side):
    """Only opening information and already available projection at each read."""
    if len(frames) != len(side):
        raise ValueError("Missing lateral inputs")
    if frames:
        opening = frames[0]["opening"]
        speed = opening["rise"]/opening["ratio"]
        first = frames[0]["choice"]["originalH"]-33.*speed/9.81
    else:
        speed, first = 2.05, 0.
    lead = (first-np.arange(len(frames)))/np.clip(speed/2.05, .85, 1.15)
    basis = np.column_stack((np.ones_like(lead), 1./(1.+np.exp((lead[:, None]+PIVOTS)/1.8))))
    pos, fall = np.mean(origin)/14., (speed-2.05)/.30
    context = np.column_stack((np.ones(3), np.full(3, pos), np.full(3, fall),
                               np.clip((np.asarray(body)-.45)/.32, -1.5, 1.5)))
    if context.shape != (3, 4) or not np.isfinite(context).all():
        raise ValueError("Invalid preparation")
    return lead, basis, context, side


def shift(features, w):
    """Bound the displacement of each successive clock transition."""
    lead, basis, context, _ = features
    if w.shape[1:] != SIZE or not np.isfinite(w).all():
        raise ValueError("Invalid timing feedback")
    raw = (w*context[None, :, None, :]).sum(3)
    offsets = 3.5*np.tanh(raw/3.5)
    return lead[None, :, None]+basis@offsets.transpose(0, 2, 1)


def rates(x, features, feedback, w):
    if feedback.shape != SHAPE or x.shape != (len(features[0]), 35):
        raise ValueError("Invalid rate field")
    z = np.broadcast_to(x, (len(w), *x.shape)).copy()
    ages = shift(features, w)
    if not len(x):
        return z
    b = np.exp(-.5*((ages[..., None]-CENTERS)/1.40)**2)
    b /= np.maximum(1., b.sum(-1, keepdims=True))
    y = np.einsum("ntij,jik->ntik", b, feedback)
    pose, speed = features[2][0, 1:3]
    z[:, :, 2:] = 0.
    z[:, :, 2::11] = y[..., 0]+speed*y[..., 1]+pose*y[..., 2]+features[3][None, :, None]*y[..., 3]
    for i in range(3):
        z[:, :, 3+i::11] = y[..., 4+i]
    return z


def contrasts(w):
    zero = np.zeros_like(w)
    wrist, generic = zero.copy(), zero.copy()
    wrist[2] = w[2]
    generic[:, :, 0] = w[:, :, 0]
    return dict(old=zero, wrist=wrist, other=w-wrist, generic=generic, full=w)
