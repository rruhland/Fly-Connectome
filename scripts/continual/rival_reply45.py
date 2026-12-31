"""CL2045. A coordinated rate adjustment around a public estimate of meeting time."""
import numpy as np

HIGH = ("high_front", "high_rear")
POSE = np.array([.027, .025, .030, .032, .044])
SPEED = np.array([.0055, .0050, .0050, .0060, .0070])


def rates(f, z, step):
    """Five angular offsets and five slope offsets. Smoothly enter and leave."""
    z = np.asarray(z, float)
    if z.shape[-1:] != (10,) or not np.isfinite(z).all():
        raise ValueError("expected ten finite coefficients")
    side = float(np.sign(f[0]))
    mirror = np.array([side, 1., 1., 1., side])
    center = np.clip(60.*f[2]-4., 13., 33.)
    time = np.arange(47)[:, None]-center
    inside = np.abs(time) < 13.
    weight = np.where(inside, np.cos(time*(np.pi/26.))**2, 0.)
    angle = weight*mirror*(z[..., None, :5]*POSE+time*z[..., None, 5:]*SPEED)
    return np.diff(angle, axis=-2)/step


def probes():
    """Antithetic directions including individual coordinates and two amplitudes."""
    gen = np.random.default_rng(204512)
    draws = gen.standard_normal((42, 10))
    unit = np.vstack([np.eye(10), draws/np.linalg.norm(draws, axis=1)[:, None]])
    return np.vstack([np.zeros((1, 10)), unit*.85, -unit*.85, unit*1.8, -unit*1.8])


class Pulse:
    """Retain an unmodified reference for the internal high stroke path follower."""
    def __init__(self, f, z, initial, limits):
        self.reference = np.array(initial[:5], dtype=float)
        self.step, self.lo, self.hi = np.asarray(limits)[:, :5]
        self.delta = rates(f, z, self.step)
        self.k = 0

    def issue(self, base):
        u = np.asarray(base)
        self.reference = np.clip(self.reference+self.step*u, self.lo, self.hi)
        command = np.clip(u+self.delta[self.k], -.8, .8)
        self.k += 1
        return command
