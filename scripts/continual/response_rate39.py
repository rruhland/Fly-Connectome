"""A public, continuous readout conditioned on measured response to positive motion."""
import numpy as np
from . import field_rates

DIM = 48


def start(static):
    p = np.zeros(DIM)
    p[4:36] = np.asarray(static)[4:]
    return p


def modify(parameters, timing, weights, ref, rate, q, dq, gap, speed):
    """Displace the three learned pitch biases, before any steering or rate limits."""
    theta = np.asarray(timing)[:, None]
    p = np.asarray(parameters).reshape(-1, DIM)
    features = np.column_stack([(gap-.065)/.10, speed/1.4, rate.mean(1)/6.,
                                (ref-q).mean(1)/12., dq.mean(1)/5.]).clip(-1.8, 1.8)
    ability = (p[:, 4:24].reshape(-1, 4, 5)*features[:, None, :]).sum(axis=2)
    latent = np.tanh(ability+theta*p[:, :4])
    output = (p[:, 24:36]+theta*p[:, 36:48]).reshape(-1, 3, 4)
    bias = (output*latent[:, None, :]).sum(axis=2)
    result = np.broadcast_to(weights, (len(q), field_rates.DIM)).copy()
    result[:, ::field_rates.WIDTH] += bias
    return result
