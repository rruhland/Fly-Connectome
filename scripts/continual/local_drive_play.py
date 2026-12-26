"""CL1543. A bounded four-read edit from the frozen CL1539 acceleration table."""
from pathlib import Path

import numpy as np

from . import signed_response as prior

ROOT = Path('artifacts/cl1543_local_drive_play')
LOCK = 'b7ef7b4d0faafb0640dd0a196105c128fe140e5600db6ea68c2c7358acc3d8c5'


def motion(q, forecast, pose, shift):
    k = round(forecast[2]*60)-4
    reads = k+np.array([3, 4])
    path = np.pad(q, ((0, 0), (k, 0), (0, 0)))
    speed_loft = prior.measure(path, reads, forecast, pose, shift)[..., :2]
    p = pose(q[:, 3:5].reshape(-1, 5)).reshape(len(q), 2, 6)
    return np.concatenate((speed_loft, p[..., :3]*1000), axis=2)


def intervention(response, pose, shift, limits, forecast, prefix, ref, rate):
    def forward(u):
        levels = prior.references(ref, u, limits)
        q = response.predict(prefix, levels[:, 1:])
        return motion(q, forecast, pose, shift)

    size = .001
    axes = np.eye(20).reshape(20, 4, 5)
    probes = rate+size*np.concatenate((axes, -axes))
    plus, minus = np.split(forward(probes), 2)
    jac = (plus-minus)/(2*size)
    scale = np.array([.05, .5, 3., 3., 3.])
    x = (jac/scale).reshape(20, -1)
    target = np.tile([2., 0., 0., 0., 0.], 2)
    edit = np.linalg.solve(x@x.T+np.eye(20)/.15**2, x@target).reshape(4, 5)
    room = np.minimum(.15, .8-abs(rate))
    delta = np.clip(edit, -room, room)
    tests = np.stack((rate, rate+delta, rate-delta))
    return delta, forward(tests), int((abs(edit) > room).sum())


class Actor:
    """Use the last two reads at the branch point. Same issued tape thereafter."""

    def __init__(self, prescription, forecast, tape, sign):
        self.prescription = prescription
        self.forecast, self.tape, self.sign = forecast, tape, sign
        self.start = round(forecast[2]*60)-4
        self.previous = None

    def __call__(self, j, q, ref):
        if j == self.start:
            self.prefix = np.stack((self.previous, q))
            self.ref = ref.copy()
            self.edit, self.predicted, self.limited = intervention(
                *self.prescription, self.forecast, self.prefix, ref, self.tape[j:j+4])
        self.previous = q.copy()
        if self.start <= j < self.start+4:
            return np.clip(self.tape[j]+self.sign*self.edit[j-self.start], -.8, .8)
        return self.tape[j]


def effects(values):
    delta = values[1:]-values[:1]
    drive = delta[:, :, 0].mean(1)
    loft = np.max(abs(delta[:, :, 1]), axis=1)
    center = np.linalg.norm(delta[:, :, 2:], axis=2).max(1)
    success = ((drive*[1., -1.] >= .05) & (loft <= .5) & (center <= 3.))
    return drive, loft, center, success
