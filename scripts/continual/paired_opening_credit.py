"""CL1674. Price an action with evidence from earlier commanded movement.

This readout has no evaluator dependency. The two choices take distinct optical
cues. Observe one movement only after its commands and encoder receipts exist.
"""
import numpy as np


def motion(du, q, models):
    """First nine complete intervals, in encoder counts, within one movement."""
    du, q, models = map(lambda x: np.asarray(x, dtype=float), (du, q, models))
    if (du.ndim != 2 or not len(du) or du.shape[1] != 3 or q.shape != (len(du)+1, 3)
            or models.ndim != 4 or models.shape[1:] != (2, 3, 8) or not len(models)
            or not all(np.isfinite(x).all() for x in (du, q, models))):
        raise ValueError('Expected a movement, one more reading and paired pitch models')
    x = np.lib.stride_tricks.sliding_window_view(
        np.pad(du[:9], ((7, 0), (0, 0))), 8, axis=0)
    pred = np.einsum('tjk,abjk->abtj', x[:, :, ::-1], models)
    return pred, np.diff(q[:10], axis=0)


class Evidence:
    """Log odds for each stored pair, independent of episode identity."""
    def __init__(self, models, recent=False):
        self.models = np.asarray(models, float)
        self.retention = 0. if recent else .5
        self.odds = np.zeros(len(models))

    def observe(self, du, q):
        pred, y = motion(du, q, self.models)
        cost = (np.minimum(abs(pred-y), 3.)**2).sum((2, 3))/(2*1.5**2)
        self.odds = self.retention*self.odds + cost[:, 1]-cost[:, 0]

    def weights(self):
        """Signed difference of posterior probabilities, zero with no evidence."""
        return np.tanh(.5*self.odds)


def kernel(x, t):
    d = np.sum((x-t)**2, axis=-1)
    return np.exp(-.5*(d-d.min()))


def contrasts(fit, hits, seeds):
    """Practice only. Do not choose the continuation on the launch being valued."""
    hits, seeds = np.asarray(hits, float), np.asarray(seeds)
    if (hits.shape != (len(seeds), 2, *fit['credit'].shape[1:])
            or len(np.unique(seeds)) < 2 or not np.isfinite(hits).all()):
        raise ValueError('Expected paired practice returns on distinct launches')
    d = .5*3.8*(hits[:, 0]-hits[:, 1])
    # The additive offset shared by every option has no effect on either argmax.
    d -= d[:, :1, :1]
    choices = []
    for seed, cue in zip(seeds, fit['revision'], strict=True):
        w = kernel(fit['revision'], cue)*(seeds != seed)
        value = np.einsum('i,ijk->jk', w/w.sum(), fit['credit'])
        choices.append(value.argmax(-1))
    return np.take_along_axis(d, np.array(choices)[:, :, None], axis=-1)[:, :, 0], d


def opening(fit, cue, weight):
    w = kernel(fit['start'], cue)
    return int(np.argmax(w @ (fit['backed'] + weight[:, None]*fit['first_delta'])))


def continuation(fit, choice, cue, weight):
    w = kernel(fit['revision'], cue)
    values = fit['credit'][:, choice] + weight[:, None]*fit['later_delta'][:, choice]
    return int(np.argmax(w @ values))
