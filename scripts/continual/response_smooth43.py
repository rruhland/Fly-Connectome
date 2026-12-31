"""CL2043. Two direct rate readouts sharing public measurements."""
import numpy as np
from . import response_rate39 as original

DIM = 39
MODES = ("full", "repeated", "adjusted", "unconditional", "stock")


def missing(trace, fresh):
    """Repeated old cues carry a decaying trace. A fresh observation resets it."""
    return np.where(fresh, 0., .5*(1.+trace))


def modify(theta, memory, prior, weights, ref, rate, q, dq, gap, speed, mode="full"):
    """Mix raw feedback before any rate limits and lateral steering."""
    if mode not in MODES:
        raise ValueError("Unknown intervention")
    if mode == "stock":
        return np.broadcast_to(weights, (len(q), original.field_rates.DIM)).copy()
    old = original.modify(prior, np.zeros(len(q)), weights, ref, rate, q, dq, gap, speed)
    if mode == "unconditional":
        return old
    p = np.asarray(theta).reshape(-1, DIM)
    err = (ref-q)/11.
    x = np.stack((np.ones_like(ref), rate/6., err, dq/5.), axis=2).clip(-2., 2.)
    if mode in ("adjusted", "full"):
        delta = (p[:, 27:].reshape(-1, 3, 4)*x).sum(2)
        old[:, ::12] += .24*delta
    if mode in ("repeated", "full"):
        z = np.column_stack([np.ones(len(q)), 2.*memory-1., (gap-.065)/.10,
                             speed/1.4, np.abs(err).mean(1)]).clip(-2., 2.)
        logits = (p[:, :15].reshape(-1, 3, 5)*z[:, None]).sum(2)
        share = (memory[:, None] > 0.)/(1.+np.exp(-logits.clip(-25., 25.)))
        alternative = (p[:, 15:27].reshape(-1, 3, 4)*x).sum(2)
        mixed = old.reshape(-1, 3, 12)
        mixed *= (1.-share[:, :, None])
        mixed[:, :, 0] += share*alternative
    return old
