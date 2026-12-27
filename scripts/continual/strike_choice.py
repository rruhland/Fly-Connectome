"""CL1727. Choose an ending from earlier awards and an ordinary strike forecast."""
from itertools import groupby
from math import exp, isfinite

WARNING = .055
MODES = ('ordinary', 'refit', 'carry', 'frozen', 'reset', 'cold', 'wrong',
         'kernel', 'fixed_ordinary', 'fixed_refit')


def pool(blocks):
    """Decreasing isotonic regression. Blocks are (first gap, last gap, wins, n)."""
    out = []
    for lo, hi, wins, n in blocks:
        while out and out[-1][2] * n <= wins * out[-1][3]:
            lo, _, a, b = out.pop()
            wins += a
            n += b
        out.append((lo, hi, wins, n))
    return out


def estimate(history, gap):
    """Pool tied gaps first. Apply one Beta(1,1) prior per fitted block."""
    if not history:
        return .85
    samples = []
    for x, pairs in groupby(sorted(history), key=lambda item: item[0]):
        y = [ok for _, ok in pairs]
        samples.append((x, x, sum(y), len(y)))
    blocks = pool((a, b, w + 1, n + 2) for a, b, w, n in pool(samples))
    last = None
    for lo, hi, wins, n in blocks:
        p = wins / n
        if last and gap < lo:
            x, prev = last
            return prev + (gap - x) / (lo - x) * (p - prev)
        if gap <= hi:
            return p
        last = hi, p
    return last[1]


def kernel(history, gap):
    """CL921 success probability on the ordinary movement."""
    wins, count = .85, 1.
    for x, ok in history:
        w = exp(-.5 * ((x - gap) / .015)**2)
        wins += w * ok
        count += w
    return wins / count


class Choice:
    """The only update interface requires one observed outcome for one action."""

    def __init__(self, prior, mode='carry'):
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.ordinary = [] if mode == 'cold' else list(prior)
        self.wins, self.visits = 0, 0

    def decide(self, gap):
        if not isfinite(gap) or gap < 0:
            raise ValueError('missing or invalid gap')
        mode = self.mode
        if mode in ('ordinary', 'refit'):
            return (gap > WARNING and mode == 'refit'), None, None
        history = self.ordinary
        if mode == 'wrong' and history:
            half = len(history) // 2
            history = [(pair[0], history[i-half][1]) for i, pair in enumerate(history)]
        if mode == 'kernel':
            p = kernel(history, gap)
            return (gap > WARNING and p <= .5), p, .5
        p = estimate(history, gap)
        q = (self.wins + 1) / (self.visits + 2)
        return (gap > WARNING and q > p), p, q

    def observe(self, gap, refit, won):
        if self.mode in ('ordinary', 'refit', 'frozen'):
            return
        if refit:
            if self.mode not in ('fixed_refit', 'kernel'):
                self.wins += int(won)
                self.visits += 1
        elif self.mode != 'fixed_ordinary':
            self.ordinary.append((gap, won))
