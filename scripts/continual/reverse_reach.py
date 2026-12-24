"""CL923. Fit both sides of a folded or extended arm during offline practice."""
from pathlib import Path
import numpy as np

from . import free_intercept as fit, posture_access as geometry

ROOT = Path('artifacts/cl923_reverse_reach')
GROUPS = ('folded', 'folded_back', 'extended', 'extended_back')


def seeds(f, origin, cap):
    # Pan rotates the tip in opposite directions depending on whether it
    # lies in front of the base or behind it. Seed roll on both faces.
    rng = np.random.default_rng(923)
    z = rng.uniform(-.5, .5, (4, 8, 12))
    side = np.sign(f[0]) or 1.
    for i in range(4):
        opened, back = divmod(i, 2)
        pan = side*(1. if opened else -1.)
        roll = -.735 + pan*(-1.6 if opened else -.7)
        if back:
            roll += np.pi*pan
        q = np.array([pan*1.2, -1.3 if opened else -1.5, .6 if opened else -1.6,
                      .6 if opened else 1., roll])
        z[i, :, :5] += (q-origin)/((f[2]*60.-4.5)*cap)
        z[i, :, 10] = np.linspace(-.87, .55, 8)
        z[i, 0, 5:10] = 0.
    return np.clip(z.reshape(-1, 12), -.99, .99)


def solve(arm, shift, origin, cap, f, limits):
    class Faces:
        def pose(self, q):
            p = arm.pose(q)
            p[p[:, 4] > 0, 3:] *= -1.
            return p

    def error(z):
        e = fit.residual(z, Faces(), shift, origin, cap, f, limits)
        # Avoid fitting an impact well before the end of the playing surface.
        x = fit.target(f, z)[0]
        return np.column_stack([e, np.maximum(0., x[:, 1]+1.30)/.01])

    z = seeds(f, origin, cap)
    damping = np.full((len(z), 1, 1), 2.)
    eye = np.eye(12)
    for _ in range(24):
        e = error(z)
        probes = (z[:, None]+.0001*eye).reshape(-1, 12)
        j = (error(probes).reshape(len(z), 12, -1)-e[:, None])/.0001
        step = np.linalg.solve(j@j.transpose(0, 2, 1)+damping*eye, j@e[:, :, None])[:, :, 0]
        trial = np.clip(z-step, -1., 1.)
        better = (error(trial)**2).sum(1) < (e**2).sum(1)
        z[better] = trial[better]
        damping = np.clip(damping*np.where(better, .45, 5.)[:, None, None], .001, 1.e7)
    e = error(z)
    t, q, _, v = fit.endpoints(z, origin, cap, 60*f[2])
    poses = arm.pose(q)
    sink = np.array([geometry.sink(p[:3]+shift, p[3:]) for p in poses])
    cost = (e**2).sum(1)+(sink/.002)**2
    ids = cost.reshape(4, 8).argmin(1)+np.arange(4)*8
    code = np.column_stack((q-origin, v, t-60*f[2]))
    return [dict(code=code[i].tolist(), cost=float(cost[i]), sink=float(sink[i]),
                 radius=float(np.linalg.norm(e[i, 1:4])*.037), face=float(poses[i, 4]),
                 pan=float(q[i, 0]), elbow=float(q[i, 2])) for i in ids]
