"""CL1549. Normal impulse coefficient for simulation-only counterfactuals."""
from .impact_law import RADIUS, equation


def apparent(settings, closing, radius):
    """Rebound relative to unperturbed local face velocity. Use m/s and m."""
    material, damping, ratio = settings
    if (not 0 <= radius <= RADIUS or not closing > 0 or not 0 < material < 1
            or damping < 0 or ratio < 0):
        raise ValueError('Outside collision domain')
    if damping > 0:
        b = closing*damping
        lo, hi = 0., min(1., 1./b)
        for _ in range(48):
            e = (lo+hi)*.5
            if equation(b, e) > 0:
                lo = e
            else:
                hi = e
        material = (lo+hi)*.5
    q = ratio*(1+4*(radius/RADIUS)**2)
    return (material-q)/(1+q)
