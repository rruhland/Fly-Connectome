"""CL1951. A continuous high forehand from public packets and references."""
import numpy as np

from .free_intercept import ramp
from .stroke_phase import renewed

DISTANCE = np.array([.08, .05, .15, .35, .35, .58])
CUE = np.array([.18, .25, .20, .50, .75, .9])


def readout(delta, labels, count=32, regularity=.09):
    distance = np.sum(delta**2, axis=1)
    idx = np.argsort(distance, kind='stable')[:count]
    basis = np.column_stack((np.ones(len(idx)), delta[idx]))
    w = np.exp(-.5*(distance[idx]-distance[idx[0]])/max(.4, .5*distance[idx[7]]))
    gram = basis.T@(w[:, None]*basis) + np.diag([0.]+[regularity]*delta.shape[1])
    return np.linalg.solve(gram, basis.T@(w[:, None]*labels[idx]))[0]


def code(bank, f):
    keys, labels = bank
    keep = np.sign(f[0]) == np.sign(keys[:, 0])
    z = readout((keys[keep]-f)/DISTANCE, labels[keep, :11], 48)
    z[10] += 60.*f[2]
    return z


def movement(z, ref, limits, lag=0., duration=4., start=1.):
    q, v, t = z[:5], z[5:10], z[10]
    k = np.arange(47)
    step, lo, hi = limits
    a = ramp(k, start)
    b = ramp(k-t+duration+2., 4.)
    c = ramp(k-t-1., 4.)
    rate = (q+(lag-duration)*v-ref)/max(t-duration-.5*start, 3.)
    path = ref + (a-b)[:, None]*rate + (b-c)[:, None]*v
    return np.clip(np.diff(np.clip(path, lo, hi), axis=0)/step, -.8, .8)


def train(games):
    x, y = [], []
    for g in games:
        obs = g['points'][0]['obs']
        for prior, r in zip(g['requests'], g['requests'][1:]):
            end = r['tick']
            start = next(k for k in range(prior['tick']+1, end+1) if obs[k][0])
            packets = [o[1] for o in obs[start:end]]
            k = sample(packets)
            if k is not None:
                x.append(packets[k])
                y.append(r['choice']['f'])
    return np.array(x), np.array(y)


def sample(packets):
    first = next((k for k, packet in enumerate(packets) if packet is not None and packet[4] < -.85), None)
    if first is not None and first+3 < len(packets) and packets[first+3] is not None:
        return first+3
    return None


def prepare(packets, ref, limits, predictor, delay=16, lateral=.17, height=1.215):
    """Common shoulder travel. Only an inward observation starts pan movement."""
    step, lo, hi = limits
    initial = np.array(ref)
    state = initial.copy()
    commands, first, sign, estimate = [], None, 0, None
    for tick, packet in enumerate(packets):
        if first is None and packet is not None and packet[4] < -.85:
            first = tick
        if first is not None and tick == first+3 and packet is not None and first >= delay:
            estimate = readout((predictor[0]-packet)/CUE, predictor[1])
            if estimate[1] >= height and abs(estimate[0]) > lateral:
                sign = np.sign(estimate[0])
        if sign:
            velocity = np.array([.62*sign, .36, .13, -.42, .35*sign])
            goal = initial+[1.16*sign, 1.24, .38, -.94, .71*sign]
            rate = np.clip((goal-state)/step, -abs(velocity), abs(velocity))
        elif tick >= delay and (first is None or first >= delay and tick < first+3):
            rate = np.zeros(5)
            rate[1] = np.clip((initial[1]+.47-state[1])/step[1], 0., .36)
        else:
            rate = np.clip((initial-state)/step, -.48, .48)
        state = np.clip(state+step*rate, lo, hi)
        commands.append(rate)
    return np.array(commands), state, sign, estimate


def rejoin(original, offset, f, limits):
    n = int(np.clip(60.*f[2]-9., 8., 23.))
    gap = offset/limits[0]
    tape = original.copy()
    for i, u in enumerate(original):
        if abs(gap).max() < 1.e-10:
            break
        tape[i] = np.clip(u-gap/max(1, n-i), -.8, .8)
        gap += tape[i]-u
    return tape


def actions(f, ref, limits, bank, lag=0., duration=4., update=None):
    old = movement(code(bank, f), ref, limits, lag, duration)
    if update is None:
        return old
    k, fresh = update
    if k+7 > 60.*fresh[2] or f[0]*fresh[0] <= 0.:
        return old
    new = movement(code(bank, fresh), ref, limits, lag, duration)
    new[k:] = rejoin(new[k:], (old[:k]-new[:k]).sum(axis=0)*limits[0],
                     np.r_[fresh[:2], fresh[2]-k/60.], limits)
    new[:k] = old[:k]
    return new
