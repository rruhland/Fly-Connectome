"""CL2072. Protect the face margin and vertical departure of one committed high drive."""
import numpy as np

from . import after_bounce as optical, rival_rise68 as prior

ROLES = ("stock", "hold", "rim", "lift", "both", "reverse")
TRACK = optical.tracking


def held(high):
    """Original high rates if no later revision is accepted."""
    drive = high.forehand
    if drive is None:
        return high.drive.copy()
    ref = high.arm.ref.copy()
    step, lo, hi = high.arm.limits
    rates = []
    for target in np.clip(drive.path[1:], lo, hi):
        u = np.clip((target-ref)/step, -.8, .8)
        ref = np.clip(ref+u*step, lo, hi)
        rates.append(u)
    return np.asarray(rates)


def encounter(body, shift, predicted, f, now):
    """Estimate the face and departure at the crossing of the already issued motion."""
    meet = optical.crossing(body, shift, predicted, f, now)
    if meet is None:
        return None
    t, q, n, tangent = meet
    i = round(t)
    if t-now < 4. or i+1 >= len(predicted):
        return None
    pose = body.pose(q)[0]
    jac = body.tangent(q)
    jac[3:] *= np.sign(pose[4])
    speed = jac@(30.*(predicted[i+1]-predicted[i-1]))
    inbound = f[3:]+(t/60.-f[2])*(np.array([0., 0., -9.81])-.13*np.linalg.norm(f[3:])*f[3:])
    push = speed[:3]@n-speed[3:]@tangent
    impulse = 1.84*push-1.77*(inbound@n)
    outgoing = .9*inbound+impulse*n
    place = pose[:3]+shift+tangent+.026*n
    if impulse < 2. or outgoing[1] < 2.2:
        return None
    travel = -place[1]/outgoing[1]
    if not .18 < travel < .80:
        return None
    clock = -np.log1p(-.54*travel)/.54
    clearance = place[2]+outgoing[2]*travel-9.81*(clock-travel)/.54
    return t, tangent, n, jac, clearance, impulse*travel


def request(meet, role):
    """One regularized joint correction for simultaneous translation and tilt."""
    if role not in ROLES[1:]:
        raise ValueError(role)
    if meet is None or role == "hold":
        return np.zeros(5)
    _, tangent, n, jac, clearance, leverage = meet
    radius = np.linalg.norm(tangent)
    # Permit margin at the center. Resist downward travel on dubious low readings.
    d = np.clip(radius-.052, 0., .044)*tangent/max(radius, .0001)
    if d[2] < 0.:
        d *= .35
    pitch = np.clip((1.01-clearance)/leverage, 0., .058)
    dn = pitch*(np.array([0., 0., 1.])-n*n[2])
    a = np.vstack((jac[:3]/.012, (n@jac[:3]-tangent@jac[3:])/.004,
                   jac[3:]/.024, np.eye(5)/.14))
    b = np.r_[d*(role != "lift")/.012, 0., dn*(role != "rim")/.024, np.zeros(5)]
    shift = np.linalg.solve(a.T@a, a.T@b)
    return np.clip(shift, -.13, .13)*(-1. if role == "reverse" else 1.)


def revise(original, step, now, meet, role):
    z = request(meet, role)
    if not z.any():
        return original
    end = min(len(original), int(meet[0]))
    length = end-now
    if length < 4:
        return original
    # Fifth degree displacement with zero rate and acceleration at both ends.
    x = np.linspace(0., 1., length+1)
    displacement = x**3*(10.-15.*x+6.*x*x)
    new = original.copy()
    new[now:end] = np.clip(original[now:end]+np.diff(displacement)[:, None]*(z/step), -.8, .8)
    return new


class Drive:
    """Replace an active high command, leaving preparation and recovery intact."""
    def __init__(self, high, models, role="both"):
        if high.branch not in prior.HIGH or role not in ROLES[1:]:
            raise ValueError("active high drive and response required")
        self.role = role
        self.body, self.shift, weights = models
        self.tape = held(high)
        self.step = high.arm.limits[0]
        ref = TRACK.references(high.arm.ref, self.tape, high.arm.limits)
        self.measured = TRACK.prediction(ref, weights)
        self.track = []
        self.first = self.meet = self.updated = None
        self.k = 0

    def issue(self, packet):
        k = self.k
        self.k += 1
        if k >= len(self.tape):
            return np.zeros(5)
        if self.first is None and k < 40:
            self.track.append(packet)
            self.first = prior.renewed(self.track)
        if self.first is not None and k == self.first[0]+4:
            fresh = prior.second(k, packet)
            if fresh is not None and 1.18 < fresh[1] < 1.48:
                self.updated = k
                self.meet = encounter(self.body, self.shift, self.measured, fresh, k)
                self.tape = revise(self.tape, self.step, k, self.meet, self.role)
        return self.tape[k]


def extend(base):
    class Controller(base):
        def __init__(self, *args, arc, **kwargs):
            super().__init__(*args, **kwargs)
            self.arc = arc

        def cue(self, t, ref, f):
            super().cue(t, ref, f)
            self.reaction = Drive(self.move.tall, self.arc) if self.branch in prior.HIGH else None

        def command(self, t, u):
            if self.reaction is None:
                return super().command(t, u)
            return self.reaction.issue(self.packet)
    return Controller
