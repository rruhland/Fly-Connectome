"""CL1789. Learn a velocity bound per joint and move spare demand earlier."""
from pathlib import Path

import numpy as np

ROOT = Path('artifacts/cl1789_joint_ceiling')
LOCK = '9415294a79d86cf9df7be5c2fb2f4b70b6ddbfd416c8a4fc820f0d74c1a18d89'
GRID = np.arange(80, 13, -1)/100
COUNT = 2*np.pi/4096
MAX = .8
LEARNERS = ('carry', 'reset', 'rotate', 'strict')
ROLES = LEARNERS + ('ordinary', 'fixed')


def infer(previous, ref, commands, angles, limits):
    """Fit the last visible position using only commands with a subsequent read."""
    if len(angles) != len(commands)+1 or np.shape(commands) != (len(commands), 5):
        raise ValueError('Incomplete intervals')
    if len(commands) < 6:
        return previous.copy(), np.zeros(5, bool)
    last = np.rint(np.asarray(angles[-3:])/COUNT)
    valid = (np.max(abs(commands[-6:]), axis=0) < 1.e-10) & (np.ptp(last, axis=0) <= 2)
    step, lo, hi = limits[:, :5]
    position = np.broadcast_to(ref, (len(GRID), 5)).copy()
    # Propagate a scalar clipped reference per candidate, never the plant.
    for u in commands:
        position += np.clip(u, -GRID[:, None], GRID[:, None])*step
        np.clip(position, lo, hi, out=position)
    err = abs(position-COUNT*last.mean(axis=0))/step
    best = np.argmin(err, axis=0)
    old = np.argmin(abs(previous-GRID[:, None]), axis=0)
    axes = np.arange(5)
    update = valid & (err[old, axes] > err[best, axes]+.04)
    return np.where(update, GRID[best], previous), valid


class Memory:
    def __init__(self, role):
        if role not in ROLES:
            raise ValueError(role)
        self.role = role
        self.capacity = np.full(5, MAX)

    def start(self, first):
        if first and self.role == 'reset':
            self.capacity.fill(MAX)
        if self.role == 'rotate':
            return np.roll(self.capacity, 2)
        if self.role == 'fixed':
            return np.full(5, .40)
        return self.capacity.copy()

    def observe(self, ref, issued, angles, limits):
        n = len(angles)-1
        if self.role not in LEARNERS:
            return None
        self.capacity, valid = infer(self.capacity, ref, issued[:n], angles, limits)
        return valid.tolist()


def distribute(prefix, target, issued, horizon, ceiling, strict=False):
    """Shift predicted lost travel into slack before the ordinary meeting time.

    prefix contains ordinary rates before the current read. issued contains
    the rates actually sent through that read's predecessor. target contains
    only the available continuation. All arguments are in stride units.
    """
    if np.shape(prefix) != np.shape(issued) or np.shape(ceiling) != (5,):
        raise ValueError('Need matched prefixes and five ceilings')
    count = min(len(target), max(0, horizon))
    clipped = np.clip(target, -ceiling, ceiling)
    offered = np.clip(target, -ceiling-.03, ceiling+.03) if not strict else clipped
    if not count:
        return offered
    loss = ((prefix-np.clip(issued, -ceiling, ceiling)).sum(axis=0)
            + (target[:count]-clipped[:count]).sum(axis=0))
    sign = np.sign(loss)
    slack = ceiling-sign*clipped[:count]
    k = (np.arange(count)+.5)*np.pi/count
    share = np.sin(k[:, None])**2 * slack
    total = share.sum(axis=0)
    fraction = np.divide(loss, total, out=np.zeros(5), where=total > 0)
    replacement = clipped[:count] + share*np.clip(fraction, -1., 1.)
    out = offered.copy()
    # Leave a little of the original excess on otherwise untouched peaks.
    out[:count] = np.where(share*fraction == 0., offered[:count],
                           np.clip(replacement, -ceiling, ceiling))
    return out


def movement(before, ordinary, horizon, ceiling, revised=None, strict=False):
    """Two causal calls. The optional revision can change only rates 4 onward."""
    tail = distribute(before, ordinary, before, horizon, ceiling, strict)
    if revised is not None:
        correction, end = revised
        if not np.array_equal(ordinary[:4], correction[:4]):
            raise ValueError('Revision reaches the past')
        past = np.vstack((before, ordinary[:4]))
        sent = np.vstack((before, tail[:4]))
        tail[4:] = distribute(past, correction[4:], sent, end-4, ceiling, strict)
    return np.vstack((before, tail))


def intent(bank, lead, speed, ref, f, revision, limits):
    """Ordinary assisted CL1609 rates and the decoder's own meeting clock."""
    from . import split_pace as pace

    before, at, last = pace.pace.begin(speed, lead, ref, limits)

    def clock(x):
        return round(max(7., 60*x[2]+pace.target.baseline(bank, x)[10]))

    initial = pace.finish(bank, f, ref, at, last, limits, {'length': 5}, 'full')
    later = None
    if revision['length'] <= 4 and revision['changed']:
        delta = revision['weight']*np.asarray(revision['delta'])
        second = pace.finish(bank, f, ref, at, last, limits, revision, 'full')
        later = second, clock(f+revision['gain']*delta)
    return before, initial, clock(f), later
