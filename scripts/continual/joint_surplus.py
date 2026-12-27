"""CL1924. Fit continuously varying direct rates on paired release outcomes."""
import numpy as np

from . import third_cycle_distill as source


def rates(x, h, onset, w):
    """Apply the new readout from the first observed low, with issued-rate memory."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    if w.ndim!=2 or w.shape[1]!=2*source.N+1 or not np.isfinite(w).all():
        raise ValueError("Expected finite parameters including last-rate coefficient")
    y = source.apply(x, h, onset, w[:,:-1])
    y[:,onset:,5::11] += 8.*w[:,None,-1,None]
    return y


def advantage(n, upper, prev, margins, paired):
    """Shape (2 materials, drops, candidates). Couple by matching release."""
    if n.shape[0]!=2 or n.shape!=upper.shape or n.ndim!=3:
        raise ValueError("Pair the same practice release under two responses")
    gain = (n+.35*upper+1.3*(n>=3)+.40*(upper>=3)-4.*(n==0)
            -.85*np.maximum(0.,prev-n))
    # Express the credit for a second lift on the weaker outcome either
    # independently (average) or jointly (minimum). Same value for equal wins.
    pair = .95*(n>=2)+.26*(upper>=2)+.30*(margins/16.).clip(-1,1)
    extra = (np.min if paired else np.mean)(pair,axis=0)
    return gain.mean((0,1))+extra.mean(0)
