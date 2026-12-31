"""CL1974. Spread abrupt reversals across the measured deceleration interval."""
import numpy as np

from .rally_rebuild import ramp, code, renewed

SPAN = np.asarray([7.5, 13., 11.5, 7., 5.])


def exchange(t, span, skew):
    """Distance during a linear velocity exchange with extra braking early."""
    z = np.clip(t/span, 0., 1.)
    return span*z*z*(.5+skew*(.5-z/3.))+np.maximum(0., t-span)


def curve(z, start, previous, count, span=SPAN, skew=.48):
    target, velocity, duration = z[:5], z[5:10], z[10]
    time = np.arange(count+1)[:, None]
    lead = 1.25
    turn = np.maximum(1., np.minimum(span, duration-5.))
    drive = turn*(.5+skew/6.)+lead
    smooth = max(1., min(4., duration-max(turn)-lead))
    x = ramp(time, smooth)
    y = exchange(time-duration+lead+turn, turn, skew)
    w = ramp(time-duration-1., 5.)
    transit = (target-start-velocity*drive-.5*smooth*previous)/np.maximum(duration-drive-.5*smooth, 2.)
    return start+(time-x)*previous+(x-y)*transit+(y-w)*velocity


def correct(path, now, z):
    """Reach a new instant, angle and rate smoothly, preserving prior samples."""
    t = z[10]
    k = int(t)
    if t-now < 6. or k+1 >= len(path):
        return path
    v = path[k+1]-path[k]
    p = path[k]+(t-k)*v
    elapsed = np.arange(len(path))[:, None]-now
    u = np.clip(elapsed/(t-now), 0., 1.)
    shift = (3.-2.*u)*u**2
    drift = (t-now)*(u-1.)*u**2+np.maximum(0., elapsed-(t-now))
    return path+shift*(z[:5]-p)+np.minimum(drift, 3.)*(z[5:10]-v)


class Drive:
    def __init__(self, bank, f, initial, previous, last_q, limits, style):
        self.limits = limits
        self.bank = bank
        self.f = np.array(f)
        self.style = style
        self.track = []
        self.previous_q = np.array(last_q)
        self.revision = None
        self.ref = np.asarray(initial)
        self.last = np.asarray(previous)*limits[0]
        self.goal = code(bank, self.f)
        self.path = curve(self.goal, self.ref, self.last, 46,
                          SPAN*1.27 if style == 'long' else SPAN)

    def update(self, k, q, fresh):
        if abs(fresh[0]) < .055 or fresh[0]*self.f[0] <= 0. or fresh[1] < 1.20:
            return
        z = code(self.bank, fresh)
        if z[10]-k < 10.:
            return
        self.goal = z
        if self.style == 'reset':
            relative = z.copy()
            relative[10] -= k
            self.path[k:] = curve(relative, q, q-self.previous_q, 46-k)
        else:
            self.path = correct(self.path, k, z)

    def write(self, k, q, ref, packet):
        if k >= 46:
            return np.zeros(5)
        self.track.append(packet)
        if self.revision is None and k < 40:
            event = renewed(self.track)
            if event is not None:
                self.revision = k
                self.update(k, q, event[1])
        step, lo, hi = self.limits
        goal = self.path[k+1]
        if self.style == 'servo':
            lag = self.path[k]-q
            prev = self.path[k-1] if k else self.path[k]-self.last
            dlag = lag-(prev-self.previous_q)
            goal = (goal+.08*(goal-self.path[k])+np.clip(.35*lag+.20*dlag, -.015, .015))
        self.previous_q = np.array(q)
        return np.clip((np.clip(goal, lo, hi)-ref)/step, -.8, .8)
