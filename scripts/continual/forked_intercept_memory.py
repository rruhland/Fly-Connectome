"""CL1912. Retrieve a pair of practiced options from public recovery observations."""
import numpy as np

from .forked_intercept import Choice, side

SCALE = np.array([.75, .45, .45, .45, .6, .2, .4, .25, .6, .8, 1.2])


def key(ref, visible):
    return None if visible is None else np.r_[ref[:5], visible]/SCALE


class Bank:
    def __init__(self):
        self.records = []

    def learn(self, observed, first, second):
        incoming = next(side(o[1]) for o in observed if side(o[1]))
        start = key(observed[0][3], observed[0][1])
        self.records.append((start, incoming > 0, np.stack((first, second))))

    def recall(self, ref, visible, limits, radius=1.5, delay=0, reverse=False):
        current = key(ref, visible)
        if not self.records or current is None:
            return None, None, None
        distances = [float(np.linalg.norm(s-current)) for s, _, _ in self.records]
        index = int(np.argmin(distances))
        value = distances[index]
        if value > radius:
            return None, index, value
        _, positive, rates = self.records[index]
        return Choice(rates, positive, ref[:5], limits, .75, delay, reverse), index, value
