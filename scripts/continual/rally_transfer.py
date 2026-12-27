"""CL1687. Refit a practice strike with an empirical per-joint speed budget."""
from pathlib import Path

import numpy as np

from . import late_meeting as meeting

ROOT = Path('artifacts/cl1687_rally_transfer')
LOCK = 'a71b2eb2dd3f74054f7e97f41e7c9e0d0a2c21f28b51c51ab595b74a5edef110'
ROLES = ('learned', 'command', 'rotated')
CHOICES = len(np.unique(meeting.SETTINGS[:, 1]))


def learn(games, limits):
    """Estimate the observed range on approaches, leaving recovery movements out."""
    deltas = []
    for game in games:
        point, = game['points']
        q = np.array([o[2][:5] for o in point['obs']])
        for request in game['requests']:
            start = request['tick']
            end = start + round(60 * request['choice']['f'][2])
            end = min(request.get('recovery', end), end)
            deltas.extend(np.diff(q[start:end+1], axis=0))
    empirical = np.quantile(abs(np.asarray(deltas)), .995, axis=0)
    command = .8 * limits[0, :5]
    learned = np.minimum(command, empirical)
    return dict(learned=learned, command=command,
                rotated=np.minimum(command, np.roll(learned, 2))), len(deltas)


def shortlist(scores):
    """The first is the model's choice. Other lateral targets are diagnostic."""
    if scores.shape != (len(meeting.SETTINGS),) or not np.isfinite(scores).all():
        raise ValueError('invalid fit scores')
    chosen = {}
    for i in np.argsort(scores, kind='stable'):
        chosen.setdefault(meeting.SETTINGS[i, 1], int(i))
    return list(chosen.values())


def refit(f, ref, prior, budget, limits, arm, shift):
    """Fit with a speed budget in radians per tick. Issue using the original units."""
    if np.any(budget <= 0) or np.any(budget > .8 * limits[0, :5]):
        raise ValueError('invalid approach budget')
    # No movement before the cue. Translate the time origin of the old solver
    # so its gradual four-tick blend can begin on this very first command.
    virtual = f.copy()
    virtual[2] += meeting.PREFIX/60.
    stationary = np.zeros((meeting.PREFIX, 5))
    fit_limits = limits[:, :5].copy()
    fit_limits[0] = budget/.8
    codes, scores, radii = meeting.fit(virtual, ref, fit_limits, arm, shift,
                                      stationary, prior)
    ids = shortlist(scores)
    normalized = meeting.decode(codes[ids], 60*virtual[2], stationary, ref, fit_limits)
    normalized = normalized[:, meeting.PREFIX:] * (fit_limits[0]/limits[0, :5])
    issued = np.pad(normalized, ((0, 0), (0, meeting.PREFIX), (0, 0)))
    assert np.max(abs(issued)) <= .8+1.e-12
    issued = np.clip(issued, -.8, .8)
    stride, lo, hi = limits[:, :5]
    path = ref + np.cumsum(issued, axis=1)*stride
    assert np.max(abs(path-np.clip(path, lo, hi))) < 1.e-10
    details = [dict(setting=i, code=codes[i].tolist(), score=float(scores[i]),
                    radius=float(radii[i])) for i in ids]
    return issued, details
