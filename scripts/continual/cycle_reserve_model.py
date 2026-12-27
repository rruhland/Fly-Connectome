"""CL1798. Offline centered vertical cycle screen. No controller imports."""
from functools import lru_cache
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, brentq, linprog, milp

from . import arrival_skill_alternative as cycle
from .cycle_reserve import STEP

LAWS = ("weak", "combined", "lively")
PERIODS = (6, 7, 8, 9)
G = 9.81


@lru_cache
def damping():
    """CL1549 combined law at center, calibrated to .62 at closing speed 2 m/s."""
    ratio = .0027 / .100
    e = .62 + 1.62*ratio

    def balance(b):
        return math.log1p(-b*e)+b*e-math.log1p(b)+b

    return ratio, brentq(balance, .001, .999/e)/2


def demand(period, law):
    """Fixed point in vertical speed and local derivative of outgoing relative speed."""
    v = G*period/60
    if law == "combined":
        q, d = damping()
        z = 2*v*d*(1+q)
        b = z/(-math.expm1(-z))-1
        y = z-b
        u = b/d-v
        e = (y/b-q)/(1+q)
        k = (b*(1-y)/(y*(1+b))-q)/(1+q)
    else:
        k = e = {"weak": .62, "lively": .78}[law]
        u = cycle.required(period, e)
    assert abs((v+u)*(1+e)-2*v) < 1.e-10 and 0 < e*k < 1
    slope = [-G*(1+i*math.sqrt(e*k))**2/((1+k)*(1+e)) for i in (1, -1)]
    return dict(e=e, k=k, need=u, rise=v*v/(2*G), slope=slope)


def position(p, n):
    """Periodic joint angles relative to rest in degrees per command count."""
    eye = np.eye(n)
    basis = []
    for gains in p[31:58].reshape(3, 9):
        end = sum(g*np.roll(eye, j, axis=0) for j, g in enumerate(np.diff(gains, prepend=0.)))
        b = np.roll(end, 1, axis=0)
        c = np.roll(end, 2, axis=0)
        f = cycle.END[None, :, None]
        value = b[:, None] + np.where(f <= .96, (.96-f)*(c-b)[:, None], (f-.96)*(end-b)[:, None])
        basis.append(STEP*value.reshape(-1, n))
    return basis


def rapid(angles):
    """Count periodic pitch direction changes within three read intervals of the last."""
    velocity = 30*(angles-np.roll(angles, 1, axis=0))
    counts = []
    for axis in velocity.T:
        active = np.flatnonzero(abs(axis) > 3.)
        signs = np.sign(axis[active])
        turns = active[signs != np.roll(signs, 1)]
        counts.append(int((np.diff(turns, prepend=turns[-1]-len(axis)) <= 3).sum()) if len(turns) else 0)
    return counts


class Model:
    def __init__(self, p, n):
        self.n = n
        self.f = cycle.delivery(p, n, "filtered")
        self.axes = position(p, n)
        self.pitch = np.hstack(self.axes)
        self.a, self.b, box = cycle.bounds(p, n)
        self.box = np.array(box[:-1])
        self.mean = np.kron(np.eye(3), np.ones(n))
        t = (np.arange(n)[:, None]+cycle.END).ravel()
        self.windows = [abs((t-at+n/2) % n-n/2) <= .30+1.e-8 for at in cycle.END]
        mid = (cycle.END+np.r_[0., cycle.END[:-1]])/60
        self.slopes = np.diff(self.f[:len(mid)], axis=0)/np.diff(mid)[:, None]

    def phase_bounds(self, j, law):
        lo, hi = demand(self.n, law)["slope"]
        tilt = self.pitch[self.windows[j]]
        slopes = self.slopes[j-1:j+1]
        a = np.vstack([self.a, tilt, -tilt, slopes, -slopes])
        b = np.r_[self.b, np.ones(2*len(tilt)), hi, hi, -lo, -lo]
        return a, b

    def maximum(self, law):
        best = None
        # Both secants entirely inside the long segment. No .96 to 1.0 jump.
        for j in range(1, len(cycle.END)-2):
            a, b = self.phase_bounds(j, law)
            x = linprog(-self.f[j], A_ub=a, b_ub=b, A_eq=self.mean,
                        b_eq=np.zeros(3), bounds=self.box, method="highs")
            if x.status == 2:
                continue
            if not x.success:
                raise ArithmeticError(x.message)
            assert (a @ x.x-b).max() < 1.e-6 and abs(self.mean @ x.x).max() < 1.e-6
            if best is None or -x.fun > best["speed"]:
                best = dict(speed=-x.fun, j=j, phase=cycle.END[j])
        return best

    def check(self, law, j, commands):
        x = np.asarray(commands).T.ravel()
        need = demand(self.n, law)["need"]
        a, b = self.phase_bounds(j, law)
        assert np.array_equal(x, x.round()) and not (self.mean @ x).any()
        assert np.all(x >= self.box[:, 0]) and np.all(x <= self.box[:, 1])
        assert (a @ x-b).max() <= 1.e-6
        speed = self.f @ x
        assert abs(speed[j]/need-1) <= .020001
        mask = self.windows[j]
        measured = np.column_stack([axis @ commands[:, k] for k, axis in enumerate(self.axes)])
        measured = measured.reshape(self.n, -1, 3)[:, -1, :]
        meas, issued = rapid(measured), rapid(commands*STEP)
        return dict(commands=commands, measured=measured, j=j, period=self.n, speed=speed[j],
                    range=[speed[mask].min(), speed[mask].max()], need=need,
                    tilt=abs(self.pitch[mask] @ x).max(), slopes=self.slopes[j-1:j+1] @ x,
                    measured_rapid=meas, issued_rapid=issued, quiet=not any(meas+issued))

    def integer(self, law, j):
        need = demand(self.n, law)["need"]
        a, b = self.phase_bounds(j, law)
        limits = [LinearConstraint(a, -np.inf, b), LinearConstraint(self.mean, 0, 0),
                  LinearConstraint(self.f[j], .98*need, 1.02*need)]
        sol = milp(np.zeros(self.f.shape[1]), integrality=1, bounds=Bounds(*self.box.T),
                   constraints=limits, options=dict(node_limit=128))
        if sol.status not in (0, 1, 2, 4):
            raise ArithmeticError(sol.message)
        info = dict(status=sol.status, message=sol.message)
        if sol.x is not None:
            info["witness"] = self.check(law, j, sol.x.round().astype(int).reshape(3, self.n).T)
        return info


def screen(p):
    curves, models = [], {}
    for n in PERIODS:
        v = models[n] = Model(p, n)
        point, window = [cycle.optimize(p, n, v.f, w)["best"] for w in (0., .30)]
        curves.append(dict(period=n, point=point, window=window,
                           slope={k: v.maximum(k) for k in LAWS}))
    results = {}
    for law in LAWS:
        def ratio(r, key):
            value = r[key]
            if key == "slope":
                value = value[law]["speed"] if value[law] else 0.
            return value/demand(r["period"], law)["need"]

        out = {k: max(ratio(r, k) for r in curves) for k in ("point", "window", "slope")}
        chosen = max(curves, key=lambda r: ratio(r, "slope"))
        n = chosen["period"]
        out["period"] = n
        if out["slope"] >= 1:
            out.update(models[n].integer(law, chosen["slope"][law]["j"]))
        results[law] = out
    return dict(curves=curves, laws=results)
