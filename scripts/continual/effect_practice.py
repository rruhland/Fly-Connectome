"""CL935. Coordinated variations of an acquired stroke in its predicted face frame."""
from pathlib import Path
import numpy as np
from scipy.stats import qmc

from . import free_intercept as flight, intercept_memory as motor

ROOT = Path('artifacts/cl935_effect_practice')
N = 48


def changes():
    # Along miss / across miss (m), two face turns (rad), normal speed
    # (m/s) and timing (cycles). Include isolated changes and mixtures.
    scale = np.array([.049, .018, .12, .12, 1.1, 1.7])
    single = np.vstack([np.eye(6), -np.eye(6), .5*np.eye(6)[[0, 4]], -.5*np.eye(6)[[0, 4]]])
    mixed = qmc.Sobol(6, seed=935).random_base2(5)*2.-1.
    mixed[:, 0] = .5+.7*mixed[:, 0]
    return np.vstack([single, mixed])*scale


def frame(arm, shift, ref, code, f):
    z = np.zeros((1, 12))
    z[0, 10] = code[10]/6.
    x = flight.target(f, z)[0][0]
    q = ref+code[:5]
    p = arm.pose(q)[0]
    gap = x-p[:3]-shift
    sign = -1. if p[4] < 0. else 1.
    n = sign*p[3:]
    tangent = gap-n*(gap@n)
    radius = np.linalg.norm(tangent)
    e = tangent/max(radius, 1.e-9)
    basis = np.stack((e, np.cross(n, e)))
    d = arm.tangent(q)
    face = sign*d[3:]
    # Differentiating signed separation includes rotation of the plane.
    drive = n@d[:3]-gap@face
    J = np.vstack((basis@d[:3], .14*basis@face, 4.*drive))
    return float(radius), J, drive


def variants(code, J, drive):
    a = changes()
    b = np.column_stack((a[:, :2], .14*a[:, 2:4], np.zeros(len(a))))
    dq = np.linalg.solve(J.T@J+.024**2*np.eye(5), J.T@b.T).T
    dv = a[:, 4:5]*drive[None, :]/(60.*(drive@drive+.02**2))
    dq = np.clip(dq, -.32, .32)
    dv = np.clip(dv, -.035, .035)
    return np.vstack([code, *(code+np.column_stack((np.roll(dq, r, axis=1),
        np.roll(dv, r, axis=1), a[:, 5])) for r in (0, 2))])


def tapes(arm, shift, ref, code, f, limits):
    dist, J, drive = frame(arm, shift, ref, code, f)
    all_codes = variants(code, J, drive)
    return dist, np.stack([motor.decode(c, 60*f[2], ref, limits) for c in all_codes])


def choose(history, f, distance, role):
    if not history:
        return 0
    x = np.array([r['f'] for r in history])
    dx = (x-f)/motor.SCALE
    gap = (np.array([r['offset'] for r in history])-distance)/.020
    cost = np.sum(dx**2, axis=1)+gap**2
    ids = np.argsort(cost, kind='stable')[:16]
    w = np.exp(-.5*cost[ids]/max(1., cost[ids[min(len(ids)-1, 3)]]*.5))
    # All actions share a factual reference per historical arrival.
    # Compare each with waiting, favoring stable outcomes on ties.
    y = np.array([np.array(r['legal'], float)+np.array(r['stable'], float) for r in history])
    if role == 'scrambled':
        y = np.roll(y, len(y)//2, axis=0)
    offset = N if role == 'rotated' else 0
    index = np.r_[0, 1+offset:1+offset+N]
    score = w@(y[ids][:, index]-y[ids, :1])
    score[0] = .5
    return int(index[np.argmax(score)])
