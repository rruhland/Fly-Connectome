"""CL824. Public side-image comparisons after the existing permission only."""

import numpy as np


def patch(empty, held, current, bounds):
    """Nearest of two templates. Refuse if they have insufficient separation."""
    left, top, right, bottom = map(round, bounds)
    h, w = empty.shape[:2]
    if not (0 <= left < right <= w and 0 <= top < bottom <= h):
        return None
    e, b, c = (im[top:bottom, left:right].astype(np.float64) for im in (empty, held, current))

    def cost(delta):
        return float(np.sum(delta*delta) / ((right-left)*(bottom-top)))

    return dict(contrast=cost(b-e)**.5, empty=cost(c-e), held=cost(c-b))


def inspect(empty, held, current, lock):
    if empty.shape != held.shape or empty.shape != current.shape:
        raise ValueError('Images differ in shape')
    x, y, r = lock[:3]
    if r <= 0.:
        raise ValueError('Invalid scale')

    def window(a, b, c, d):
        return patch(empty, held, current, (x+a*r, y+b*r, x+c*r, y+d*r))

    return dict(left=window(-1.6, -1.8, -1.1, -.5), right=window(1.1, -1.8, 1.6, -.5),
                center=window(-.4, -.4, .4, .4))


def permissions(at, evidence, stale):
    """Do not add or retime permission. Missing evidence stays unresolved."""
    if at is None:
        return dict.fromkeys(('base', 'flanks', 'center', 'both', 'stale'))

    def accept(items):
        def closer(key, target):
            p = items.get(key)
            other = 'held' if target == 'empty' else 'empty'
            return p is not None and p['contrast'] >= 20 and p[target] < p[other]
        return (closer('left', 'held') and closer('right', 'held'), closer('center', 'empty'))

    flank, center = accept(evidence)
    return dict(base=at, flanks=at if flank else None, center=at if center else None,
                both=at if flank and center else None, stale=at if all(accept(stale)) else None)
