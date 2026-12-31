"""CL2068. Reconsider a downward optical revision during a high drive."""
import numpy as np

from . import arrival_clock as camera
from .stroke_phase import renewed

HIGH = ("high_front", "high_rear")
RADIUS = .020
WAIT = 4
FIXED = ("stock", "hold", "wait", "up", "confirm")
ADAPTIVE = ("warm", "frozen", "cold", "reset", "reverse")
ROLES = FIXED + ADAPTIVE


def features(f, new, packet, previous):
    """Agreement of a rising reading with the cue and a two-read secant."""
    if packet is None or previous is None or f[1] < 1.08:
        return None
    if any(np.shape(v) != (6,) or not np.isfinite(v).all()
           for v in (f, new, packet, previous)):
        return None
    return np.array([1., (f[1]-1.16)*5., (new[1]-f[1])*15., (new[2]-f[2])*50.,
                     (new[5]-f[5])*3., (new[4]-f[4])*3., (packet[2]-.9)*10.,
                     (packet[5]-2.5)*2., ((packet[2]-previous[2])*30.-packet[5])*2.])


class Height:
    """A late incoming optical packet supplies the regression target."""
    def __init__(self):
        self.gram = 2.*np.eye(9)
        self.rhs = np.zeros(9)
        self.n = 0

    def predict(self, x):
        return 0. if x is None else float(x@np.linalg.solve(self.gram, self.rhs))

    def observe(self, x, delta):
        if x is not None and np.isfinite(delta):
            self.gram += np.outer(x, x)
            self.rhs += x*delta
            self.n += 1


def second(k, packet):
    if (packet is None or np.shape(packet) != (6,) or not np.isfinite(packet).all()
            or packet[1] <= -1.34 or packet[4] >= -.85 or packet[2] <= .78):
        return None
    try:
        new = camera.flight(packet, True)[0]
    except ValueError:
        return None
    new[2] += k/60.
    return new


def defer(f, new, role, bias=0.):
    if role not in ROLES:
        raise ValueError(role)
    if role in ("wait", "hold"):
        return True
    if role == "stock" or new[1] >= f[1]:
        return False
    if role in ADAPTIVE:
        return (-bias if role == "reverse" else bias) >= RADIUS
    return True


class Reading:
    """One possible revision. Only the decision packet and earlier reads enter it."""
    def __init__(self, f, role="confirm", model=None):
        if role not in ROLES or role in ADAPTIVE and model is None:
            raise ValueError(role)
        self.f = np.array(f, float)
        self.role, self.model = role, model
        self.track = []
        self.first = self.key = self.bias = self.later = self.choice = None
        self.done = False

    def read(self, packet):
        k = len(self.track)
        if self.done or k >= 40:
            return None
        self.track.append(packet)
        if self.first is None:
            self.first = renewed(self.track)
            if self.first is None:
                return None
            tick, fresh = self.first
            assert k == tick
            self.key = features(self.f, fresh, packet, self.track[-3])
            self.bias = self.model.predict(self.key) if self.model is not None else 0.
            if defer(self.f, fresh, self.role, self.bias):
                self.done = self.role in ("hold", "up")
                return None
            self.done = True
            self.choice = self.first
            return self.choice
        if k != self.first[0]+WAIT:
            return None
        self.done = True
        fresh = second(k, packet)
        self.later = fresh
        if fresh is not None and (self.role == "wait" or fresh[1] >= self.f[1]+RADIUS):
            self.choice = (k, fresh)
        return self.choice


class Drive:
    """Wrap the original committed high controller. Keep the early preparation."""
    def __init__(self, high, role="confirm", model=None):
        if high.branch not in HIGH:
            raise ValueError("expected an active high drive")
        self.high = high
        self.reading = Reading(high.f, role, model)
        self.k = 0
        if high.forehand is not None:
            # This class owns the one optical revision.
            high.forehand.revision = -1

    def issue(self, packet, q, ref):
        k = self.k
        self.k += 1
        if k >= 46:
            return np.zeros(5)
        a = self.high
        change = self.reading.read(packet)
        if change is not None:
            a.revision = k
            if a.forehand is not None:
                a.forehand.update(k, np.asarray(q[:5]), change[1])
            else:
                a.drive = a.arm.stroke(a.f, None, True, change)
        if a.forehand is not None:
            return a.forehand.write(k, np.asarray(q[:5]), np.asarray(ref[:5]), packet)
        return a.drive[k]


def extend(base):
    """Use this controller factory with the CL1980 public player family."""
    class Controller(base):
        def cue(self, t, ref, f):
            super().cue(t, ref, f)
            self.rising = Drive(self.move.tall) if self.branch in HIGH else None

        def command(self, t, u):
            if self.rising is None:
                return super().command(t, u)
            return self.rising.issue(self.packet, self.q, self.ref)
    return Controller
