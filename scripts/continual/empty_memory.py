"""CL901. Estimate hand edges from a public image captured before the offer."""
from functools import partial
from unittest.mock import patch
import numpy as np
from . import release_identity, separation, support_relock_play


class Support:
    """Measure the end of a newly occupied strip beside the held object."""

    def __init__(self, empty, image, x, y, radius, side):
        self.empty, self.r, self.y = empty, radius, y
        self.a, self.b = sorted(round(x+side*d*radius) for d in (1.06, 1.54))
        self.valid = True
        self.origin = self.locate(image, .90)
        self.valid = self.origin is not None

    def locate(self, image, down):
        if not self.valid:
            return None
        r = self.r
        a, b = self.a, self.b
        y0 = max(0, round(self.y-3*r))
        y1 = min(image.shape[0], round(self.y+(min(6., down)+1.6)*r))
        if a < 0 or b > image.shape[1] or b-a < 3 or self.empty.shape != image.shape:
            return None
        # Clip the influence of a single high-contrast wall edge or JPEG halo.
        diff = image[y0:y1, a:b].astype(float)-self.empty[y0:y1, a:b]
        changed = np.clip((np.linalg.norm(diff, axis=2)-12)/18, 0, 1).mean(axis=1)
        n = round(.70*r)
        if n < 2 or len(changed) < 2*n:
            return None
        support = np.convolve(changed, np.ones(n)/n, 'valid')
        u, v = support[:-n], support[n:]
        i = int(np.argmax(u-v))
        if u[i] < .52 or v[i] > .28:
            return None
        return y0+i+n


class Observe:
    def __init__(self, empty=None):
        self.actor = support_relock_play.Guard()
        self.shape = partial(Support, empty) if empty is not None else separation.Flank
        self.extra = release_identity.Release()
        self.at = None
        self.history = []

    def observe(self, row, wrist, now):
        with patch.object(separation, 'Flank', self.shape):
            g = self.actor.observe(row, wrist, now)
        lock = self.actor.gap.lock if g['reacquired'] else None
        self.extra.observe(now, row['stamp'], row['ball'], wrist, lock, g['verified'])
        if self.at is None and g['verified']:
            self.at = now
        if lock or g['evidence'] or g['verified']:
            self.history.append(dict(g, edges=[t.origin if t.valid else None for t in self.actor.gap.tips]))

    def result(self):
        d = self.extra.decision
        return dict(at=self.at, checked=d['either'] if d else None, history=self.history)
