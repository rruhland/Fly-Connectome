"""CL2015. Learn a broad power stroke and when a visible departure warrants it."""
import numpy as np

from .free_intercept import ramp

ROLES = ("stock", "frozen", "reset", "carry", "reverse", "brief")


def learned_speed(effect, scale):
    """Terminal-rate response to CL1976 paired variations in prior practice."""
    # Signed horizontal, forward and vertical speed, signed width and depth.
    change = np.asarray(effect)[5:10, :5]
    target = np.array([0., .27, .105, 0., .18])
    w = np.linalg.solve(change @ change.T + .0025 * np.eye(5), change @ target)
    return np.clip(w, -2.6, 2.6) * np.asarray(scale)[5:10]


def window(t, brief=False):
    """A velocity plateau, balanced up to the expected command-side meeting."""
    if not 9. < t < 41.:
        raise ValueError("meeting outside motion")
    onset = t - (2.75 if brief else 4.75)
    width = 1.25 if brief else 3.
    k = np.arange(47)
    # Integral of a smooth transition with no instantaneous velocity change.
    def stroke(x):
        return ramp(x-onset+width, width)-ramp(x-t-1., 3.)

    # The acquisition movement advances the reference by 1.5 reads.
    # Spread the take-back over the already available approach interval.
    end = t-1.5
    balance = stroke(end) * (.5-.5*np.cos(np.pi*np.clip(k/(onset-width), 0., 1.)))
    return np.diff(stroke(k)-balance)


def command(tape, code, step, speed, strength, side, *, brief=False):
    """Change five normalized joint rates, subject to the original hard limit."""
    if side not in (-1, 1) or not np.isfinite(strength) or abs(strength)>1.:
        raise ValueError("invalid movement")
    if strength == 0.:
        return tape
    signed = speed * np.array([side, 1., 1., 1., side])
    motion = window(code[10], brief)[:, None] * (strength * signed / step)
    return np.clip(tape+motion, -.80, .80)


def depth(packet):
    """Use a drag approximation on a visible outgoing packet before the net."""
    if packet is None:
        return None
    x = np.asarray(packet)
    if x.shape!=(6,) or not np.isfinite(x).all():
        return None
    _, y, z, _, v, w = x
    if not (-.68 <= y <= -.15 and z>.78 and v>.7):
        return None
    t = (w+np.sqrt(w*w+19.62*(z-.78)))/9.81
    return float(np.clip(y-v*np.expm1(-.45*t)/.45, -.5, 1.55))


def context(f):
    x, z, t, u, v, w = f
    a = np.array([1., abs(x)-.23, z-.97, t-.42, u*np.sign(x), v+3.4, w])
    return np.clip(a / [1., .18, .12, .15, .7, 1.1, 1.35], -2., 2.)


class Memory:
    """An online estimate for the unmodified wide motor from its previous returns."""
    def __init__(self):
        self.gram = np.diag([5.]+[16.]*6)
        self.rhs = np.zeros(7)
        self.count = 0

    def record(self, forecast, landing):
        if landing is None:
            return
        a = context(forecast)
        self.gram += np.outer(a, a)
        self.rhs += a*(landing-.44)
        self.count += 1

    def predict(self, forecast):
        return .44 + float(context(forecast) @ np.linalg.solve(self.gram, self.rhs))

    def weight(self, forecast):
        return float(np.clip((.67-self.predict(forecast))/.35, 0., 1.))


def strengths(f, carry, reset):
    amount = carry.weight(f)
    return dict(stock=0., frozen=Memory().weight(f), reset=reset.weight(f),
                carry=amount, reverse=-amount, brief=amount)
