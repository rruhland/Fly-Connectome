"""CL1566. Judge two uses of a prior lesson from the current observed displacement."""
from pathlib import Path

import numpy as np

from .optical_channels import K, SCALE

ROOT = Path('artifacts/cl1566_motion_witness')
ROLES = ('rolling', 'lookup', 'phase', 'unit', 'raw')


def features(first, position, forecast):
    """No velocity from the fourth follow-up enters this estimate."""
    if first is None or position is None:
        return None
    dt = K / 60.
    v = np.array(first[3:])
    a = np.array([0., 0., -9.81]) - .13 * np.linalg.norm(v) * v
    secant = np.subtract(position, first[:3]) / dt
    d = (secant - v - .5 * dt * a) / .16
    context = np.array([1., (first[2]-1.4)/.4, v[1]+4.5, (forecast[2]-.4)/.1])
    return np.r_[1., np.outer(context, d).ravel()]


class Witness:
    def __init__(self):
        self.gram = np.eye(13)
        self.cross = np.zeros((13, 3))
        self.n = 0

    def predict(self, x):
        if x is None:
            return None
        return x @ np.linalg.solve(self.gram, self.cross)

    def observe(self, x, first, later):
        if x is None or later is None:
            return
        y = np.subtract(later[:3], first[:3]) / SCALE
        self.gram += np.outer(x, x)
        self.cross += np.outer(x, y)
        self.n += 1


def decide(prediction, evidence, gain):
    if prediction is None:
        return 0, 0
    full = evidence[:3] / SCALE
    benefit = (prediction - gain * full)**2 - (prediction - full)**2
    choice = int(benefit[:2].sum() > 0.) + 2 * int(benefit[2] > 0.)
    tied = 3 if benefit.sum() > 0. else 0
    return choice, tied


def decisions(predictions, evidence, gain):
    online, tied = decide(predictions['online'], evidence, gain)
    return dict(online=online, tied=tied, swapped=(0, 2, 1, 3)[online],
                fixed=decide(predictions['fixed'], evidence, gain)[0],
                cold=decide(predictions['cold'], evidence, gain)[0])
