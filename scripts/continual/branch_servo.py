"""CL1917. Re-time and steer a practiced movement at each public reading."""
import numpy as np

from .arrival_clock import PLANE, flight


class Arrival:
    def __init__(self, plane):
        self.plane = plane
        self.falling = self.bounced = False

    def read(self, x):
        if x is None or x[4] >= -.85 or x[1] <= PLANE:
            return None
        self.falling |= x[5] < -.2
        self.bounced |= self.falling and x[5] > .2
        p, _ = flight(x, self.bounced)
        dt = (self.plane-PLANE)/p[4]
        return np.array([p[0]+dt*p[3], p[1]+dt*(p[5]-4.905*dt),
                         60*(p[2]+dt), p[3], p[4], p[5]-9.81*dt])


def response(traces):
    """One-pole tracking model, per joint, from public practice only."""
    xx, xy = np.full(5, .001), np.full(5, .0005)
    for obs in traces:
        q, ref = (np.array([r[j][:5] for r in obs]) for j in (2, 3))
        error = ref[1:]-q[:-1]
        xx += (error**2).sum(0)
        xy += (error*np.diff(q, axis=0)).sum(0)
    return np.clip(xy/xx, .15, 1.)


def interp(a, t):
    t = np.clip(t, 0, len(a)-1)
    j = min(int(t), len(a)-2)
    return a[j]+(a[j+1]-a[j])*(t-j)


class Practice:
    """Contact estimate by nearest approach of camera and measured arm."""
    def __init__(self, obs, arm, shift):
        self.q, self.ref = (np.array([r[j][:5] for r in obs]) for j in (2, 3))
        pose = arm.pose(self.q)
        xyz = pose[:, :3]+shift
        self.hit = min((k for k, (_, x, *_) in enumerate(obs)
                        if x and x[4] < -.85 and x[1] < -1.),
                       key=lambda k: np.linalg.norm(obs[k][1][:3]-xyz[k]))
        self.plane = xyz[self.hit, 1]
        reader = Arrival(self.plane)
        self.forecast = [reader.read(o[1]) for o in obs]
        self.pose = pose[self.hit]


def bounded(j, err, lo, hi):
    """Damped differential inverse, fixing the worst saturated joint in turn."""
    active = np.ones(5, bool)
    dq = np.zeros(5)
    for _ in range(5):
        a = j[:, active]
        dq[active] = np.linalg.solve(a.T@a+.028**2*np.eye(a.shape[1]),
                                     a.T@(err-j[:, ~active]@dq[~active]))
        gap = dq-np.clip(dq, lo, hi)
        i = np.argmax(abs(gap))
        if abs(gap[i]) < 1e-12:
            break
        dq[i] = np.clip(dq[i], lo[i], hi[i])
        active[i] = False
    return dq


class Servo:
    def __init__(self, choice, practice, beta, arm, mode, hindsight=None):
        self.choice, self.practice, self.arm = choice, practice, arm
        self.beta, self.mode, self.hindsight = beta, mode, hindsight
        self.log = []
        self.delay = 0.
        self.error = None
        self.speed = np.zeros(5)
        self.offset = np.zeros(5)
        self.k = 0

    def command(self, x, q, ref):
        k, a = self.k, self.choice
        self.k += 1
        if k < a.rates.shape[1]:
            raw = a.command(x, ref)
        else:
            raw = np.zeros(5)
        if a.branch is None or self.mode == 'unchanged':
            return raw
        p = self.practice[a.branch]
        if k == a.read:
            self.reader = Arrival(p.plane)
        current = self.reader.read(x)
        base = p.forecast[k] if k < len(p.forecast) else None
        if (current is not None and base is not None and
                (self.mode != 'first' or self.error is None)):
            delta = current[:3]-base[:3]
            if self.hindsight is not None:
                delta = np.asarray(self.hindsight)
            if self.mode == 'reverse':
                delta = -delta
            if self.mode == 'timing':
                delta[:2] = 0.
            delta = np.clip(delta, [-.18, -.06, -7], [.18, .06, 7])
            self.error = delta if self.error is None else .55*self.error+.45*delta
            self.velocity = base[3:]
        if self.error is None or (not self.error.any() and not self.log):
            return raw
        # Compare the measured movement and reference to their matching phase.
        t = k-self.delay
        horizon = p.hit-t
        measured = q-interp(p.q, t)
        issued = ref-interp(p.ref, t)
        free = issued+(measured-issued)*(1-self.beta)**max(1., horizon)
        goal = p.q[p.hit]
        now = goal+free
        pose = self.arm.pose(now)[0]
        w = self.velocity/self.velocity[1]
        project = np.eye(6)
        project[:3, 1] -= w
        project[1, 1] = .10
        project[3:, 3:] *= .32
        err = p.pose-pose
        err[[0, 2]] += self.error[:2]
        # Preserve the practiced drive through contact. Shift in depth buys time.
        room = p.ref[p.hit-3:p.hit+1]
        lower = a.lo-room.min(0)
        upper = a.hi-room.max(0)
        delta = bounded(project@self.arm.tangent(now), project@err,
                        lower-free, upper-free)
        depth = pose[1]-p.pose[1]
        wanted = self.error[2]+60*depth/self.velocity[1]
        if horizon > 4:
            self.delay += np.clip((wanted-self.delay)*.32, -.35, .35)
        scale = np.clip((horizon-4)/4, 0, 1)
        speed = delta*scale/max(horizon-7, 3)
        if self.mode == 'timing':
            speed[:] = 0.
        self.speed += np.clip(speed-self.speed, -.007, .007)
        self.speed = np.clip(self.speed, -.034, .034)
        self.offset = np.clip(self.offset+self.speed, lower, upper)
        desired = interp(p.ref, k+1-self.delay)+self.offset
        u = np.clip((desired-ref)/a.step, -.8, .8)
        self.log.append([k, self.error.tolist(), float(self.delay), self.offset.tolist(),
                         free.tolist(), (pose-p.pose).tolist()])
        return u
