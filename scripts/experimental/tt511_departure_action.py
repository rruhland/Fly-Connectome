"""Bounded public face/drive exploration around TT503's current desired pose.

Only camera ball estimates, measured encoders, reference, and a previously
RGB-calibrated body map enter this direct actuator. No forecast scores.
"""
from copy import copy, deepcopy
from time import process_time

import numpy as np

from . import tt503_factored_servo as stock
from . import tt475_impact_policy as body

THETA = (.0, -.08, -.04, .04, .08)
DRIVE = (.0, -.024, -.012, .012, .024)


def smooth(x):
    x = np.clip(x, 0., 1.)
    return x*x*(3.-2.*x)


def axes(x):
    forward = -np.asarray(x[3:6], dtype=float)
    forward /= max(.1, np.linalg.norm(forward))
    up = np.array([0., 0., 1.])-forward*forward[2]
    up /= max(.1, np.linalg.norm(up))
    lateral = np.cross(up, forward)
    return np.array([lateral, up, forward])


def geometry(mapper, q):
    q = np.asarray(q)
    z = mapper.predict(q)[0]
    n = z[3:]/max(.01, np.linalg.norm(z[3:]))
    perturb = np.eye(6)[:5]*.002
    values = mapper.predict(np.r_[q[None]+perturb, q[None]-perturb])
    normals = values[:, 3:]/np.maximum(.01, np.linalg.norm(values[:, 3:], axis=1))[:, None]
    normal_j = (normals[:5]-normals[5:]).T/.004
    center_j = (values[:5, :3]-values[5:, :3]).T/.004
    return z[:3], n, center_j, normal_j


def compose(target, x, amount, family, lo, hi):
    mapper, _ = body.body()
    base = np.clip(np.asarray(target), lo, hi)
    if not amount:return base, None
    center, normal, jp, jn = geometry(mapper, base)
    frame = axes(x)
    sign = 1. if normal@frame[2] >= 0. else -1.
    normal, jn = normal*sign, jn*sign
    up = np.array([0., 0., 1.])-normal*normal[2]
    up /= max(.1, np.linalg.norm(up))
    side = np.cross(normal, up)
    J = np.vstack((frame@jp, up@jn, side@jn))
    scale = np.array([.006, .006, .015, .06, .04])
    desired = np.array([0., 0., 0., amount if family == 'tilt' else 0., 0.])
    if family == 'drive':desired[:3] = (frame@normal)*amount
    A = J/scale[:, None]
    delta = np.linalg.solve(A.T@A+.03*np.eye(5), A.T@(desired/scale))
    delta = np.clip(delta, np.maximum(-.12, lo[:5]-base[:5]), np.minimum(.12, hi[:5]-base[:5]))
    # Bound the actual nonlinear mapped reference shift after joint clipping.
    # This is a geometric guard, not a nominal score or a return prediction.
    for _ in range(9):
        candidate = base.copy();candidate[:5] += delta
        value = mapper.predict(candidate)[0]
        move = frame@(value[:3]-center)
        n = value[3:]/max(.01, np.linalg.norm(value[3:]))*sign
        angle = float(np.arccos(np.clip(n@normal, -1., 1.)))
        limit = .026 if family == 'drive' else .018
        if np.linalg.norm(move[:2]) <= .008 and abs(move[2]) <= limit and angle <= .105:
            return candidate, dict(requested=amount, mapped_center_change=move.tolist(),
                mapped_normal_angle_rad=angle, requested_joint_delta=delta.tolist())
        delta *= .5
    return base, dict(requested=amount, mapped_center_change=[0., 0., 0.],
        mapped_normal_angle_rad=0., requested_joint_delta=[0.]*5)


class Player(stock.Player):
    def __init__(self):
        super().__init__('phased')
        self.amount, self.family, self.enabled = 0., 'tilt', False
        self.finished = False
        self.moves = []
        self.last_target = None

    def configure(self, family, amount):
        self.family, self.amount, self.enabled, self.finished = family, amount, True, False
        self.moves = []

    def command(self, x, q, ref, stride, lo, hi):
        clock = process_time()
        raw = self.observed.base(x, q)
        key = self.observed.key(x, q, ref, raw)
        target, age, _ = self.prior.observe(x, q, raw)
        if age >= 0:
            self.tree, self.keys, self.targets = self.heads[age]
            target[:5] += self.adjustment(key)
        self.last_target = target.copy()
        nominal = np.clip((np.clip(target, lo, hi)-ref)/stride, -.8, .8)
        detail = None
        if self.enabled and not self.finished and x is not None:
            if x[4] > .7:
                self.finished = True
            elif x[4] < -1. and x[1] < -.42:
                ramp = float(smooth((-x[1]-.42)/.48)) if self.family == 'tilt' else float(smooth((-x[1]-.85)/.75))
                target, detail = compose(target, x, ramp*self.amount, self.family, lo, hi)
        output = np.clip((np.clip(target, lo, hi)-ref)/stride, -.8, .8)
        if detail is not None:
            self.moves.append(dict(t=self.calls, **detail,
                actually_issued_delta=(output-nominal).tolist(), nominal_u=nominal.tolist()))
        self.calls += 1;self.cpu += process_time()-clock
        return output


def clone(player):
    out = copy(player)
    out.observed = deepcopy(player.observed)
    out.prior = deepcopy(player.prior)
    out.moves = []
    return out
