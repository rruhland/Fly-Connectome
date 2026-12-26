"""CL1531. Predict an absolute movement for each branch using public state."""
from dataclasses import dataclass
import numpy as np

from . import signed_response as prior

KNOTS = np.array([-2., -1., -.5, -.25, 0., .25, .5, 1., 2.])
BRAKING = np.array([0., .5, 1., 2., 3.])


def features(q, refs, stride, nonlinear):
    """Last three measurements and previous and next references, in time order."""
    earlier, previous, current = q[..., -3, :], q[..., -2, :], q[..., -1, :]
    before, after = refs[..., -2, :], refs[..., -1, :]
    gap = (after-current)/stride
    speed = (current-previous)/stride
    base = np.stack((gap, speed, (previous-earlier)/stride, (after-before)/stride,
                     current, np.ones_like(current)), axis=-1)
    if not nonlinear:
        return base
    residual = gap[..., None]-BRAKING*speed[..., None]
    axes = np.concatenate((speed[..., None], residual), axis=-1)
    hinge = np.maximum(axes[..., None]-KNOTS, 0.)
    return np.concatenate((base, hinge.reshape(*gap.shape, -1)), axis=-1)


@dataclass
class Response:
    weights: np.ndarray
    low: np.ndarray
    high: np.ndarray
    nonlinear: bool

    def predict(self, prefix, levels, stride):
        if prefix.shape != (prior.ORIGIN+1, prior.JOINTS):
            raise ValueError('Forecast needs exactly the shared prefix')
        if not (levels[:, :prior.ORIGIN+1] == levels[0, :prior.ORIGIN+1]).all():
            raise ValueError('Reference tapes disagree before the forecast')
        q = np.empty_like(levels)
        q[:, :prior.ORIGIN+1] = prefix
        for j in range(prior.ORIGIN, levels.shape[1]-1):
            x = features(q[:, j-2:j+1], levels[:, j:j+2], stride, self.nonlinear)
            v = np.einsum('baf,af->ba', x, self.weights)
            q[:, j+1] = q[:, j]+stride*np.clip(v, self.low, self.high)
        return q


def train(cases, limits):
    x, y = [], []
    stride = limits[0]
    for case in cases:
        count = min(min(case.steps), int(np.ceil(case.arrival)))
        levels = prior.references(case.ref, case.rate[:, :count-1], limits)
        # Predict interval j from encoders through j and reference through j+1.
        j = np.arange(prior.ORIGIN, count-1)
        q = case.q[:, j[:, None]+np.arange(-2, 1)]
        refs = levels[:, j[:, None]+np.arange(2)]
        z = features(q, refs, stride, nonlinear=True)
        x.append(z.reshape(-1, prior.JOINTS, z.shape[-1]))
        target = (case.q[:, j+1]-case.q[:, j])/stride
        y.append(target.reshape(-1, prior.JOINTS))
    x, y = np.concatenate(x), np.concatenate(y)
    models = {}
    for name, length in (('linear', 6), ('hinges', x.shape[-1])):
        weights = []
        for axis in range(prior.JOINTS):
            a = np.ascontiguousarray(x[:, axis, :length])
            gram = a.T@a+.1*np.eye(length)
            weights.append(np.linalg.solve(gram, a.T@y[:, axis]))
        models[name] = Response(np.stack(weights), y.min(0), y.max(0), name == 'hinges')
    return models, len(x)
