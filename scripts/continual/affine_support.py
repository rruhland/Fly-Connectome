"""CL1445. Calibrated local motor response with finite support for extrapolation."""
import numpy as np
from .affine_history import COUNT, WIDTH, Surface


def resample(kernels, cadence):
    """Time-integrate nominal 30 Hz impulse bins across eight forecast lags."""
    ratio = 1. if np.isnan(cadence) else np.exp(cadence)*.03
    edges = np.arange(9)*ratio
    integral = np.clip(edges[:, None] - np.arange(8), 0., 1.)
    return kernels @ np.diff(integral, axis=0).T


def residuals(x, y, w, query, kernel):
    """Predict all residuals from one local solve by linearity in the labels."""
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 1.e-200)
    center = np.einsum('an,naj->aj', w, x)
    design = (x - center).transpose(1, 0, 2)
    moment = (design*w[..., None]).transpose(0, 2, 1)
    direction = np.linalg.solve(moment@design + .01*np.eye(WIDTH),
                                (query-center)[..., None])[..., 0]
    alpha = w + np.einsum('ai,ain->an', direction, moment)
    local = np.einsum('an,na->a', alpha, y)
    fitted = np.einsum('an,naj->aj', alpha, x[:, :, :8])
    old = np.einsum('aj,kaj->ka', fitted, kernel)
    baseline = np.einsum('aj,kaj->ka', query[:, :8], kernel)
    return baseline, local - old, local


class Calibrated(Surface):
    """Prior coefficients are fixed, online training uses public receipts only."""

    def __init__(self, broad, generic):
        self.kernels = np.stack((np.array(broad).reshape(3, 8), np.tile(generic, (3, 1))))
        if not np.isfinite(self.kernels).all():
            raise ValueError('Need finite impulse responses')
        super().__init__()

    def predict(self, controls, frozen):
        x, y = self.x[:self.n], self.y[:self.n]
        dx = x - self.pending
        distance = np.einsum('naj,naj->an', dx, dx)
        distance = (7*distance + distance.sum(axis=0))/8
        d = self.direction[:self.n] - self.opening
        dt = self.clock[:self.n] - self.cadence
        context = np.exp(-2*np.einsum('ij,ij->i', d, d) - 8*np.where(np.isnan(dt), 0., dt)**2)
        mass = context / (COUNT**2 + distance)**2
        support = (context / (1 + distance/(WIDTH*COUNT**2))**2).sum(axis=1)
        shrink = support/(1 + support)
        kernel = resample(self.kernels, self.cadence)
        prior, correction, local = residuals(x, y, mass, self.pending, kernel)
        p = prior + shrink*correction
        if not controls:
            return p[0]
        command = (context / (1 + (dx[:, :, 0].T/COUNT)**2)**2).sum(axis=1)
        self.evidence = np.stack((support, command))
        return dict(broad=p[0], generic=p[1], zero=shrink*local,
                    slope=prior[0]+correction[0], fixed=prior[0], local=local)
