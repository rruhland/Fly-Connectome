"""CL883. Independent endpoint displacements and speeds. Offline search only."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import racket_drive as source
from .racket_drive import job, fork, engine

ROOT = Path('artifacts/cl883_velocity_space')
SCALE = np.array([.042, .06, .06, .10, .065, .011, .026, .026, .038, .014])
BATCH = 32


def basis(n, clock):
    # Position and slope of a cubic at one tick before the forecast.
    t = np.arange(n+1)-4.
    duration = clock-5.
    assert duration > 0
    a = np.clip(t/duration, 0., 1.)
    position = a*a*(3.-2.*a)
    speed = duration*a*a*(a-1.)
    # Continue smoothly, reducing the added displacement rate to zero.
    b = np.clip((t-duration)/6., 0., 1.)
    speed += 6.*b*(1.-b/2.)
    return np.stack([position, speed], axis=1)


def generate(ref, tape, clock, z, limits):
    stride, lo, hi = limits
    change = (z*SCALE).reshape(-1, 2, 5)
    d = np.einsum('ij,bjk->bik', basis(len(tape), clock), change)
    base = job.bridge.references(tape, ref[:5], limits)
    q = np.broadcast_to(base[0], (len(z), 5)).copy()
    u = np.empty((len(z), *tape.shape))
    for i in range(len(tape)):
        # Clamp the desired reference itself before forming an increment.
        target = np.clip(base[i+1]+d[:, i+1], lo, hi)
        u[:, i] = tape[i] if i < 4 else np.clip((target-q)/stride, -.8, .8)
        q = np.clip(q+stride*u[:, i], lo, hi)
    u[~z.any(1)] = tape
    return u


def objective(out):
    # Diagnostic only. Score a rough landing from the post-impact velocity.
    dep = out['exit']
    v, p = dep[:, 2:5], dep[:, 5:8]
    flight = (v[:, 2]+np.sqrt(np.maximum(0., v[:, 2]**2+19.62*(p[:, 2]-.78))))/9.81
    drag = .13*np.linalg.norm(v, axis=1)
    time = np.log1p(np.maximum(0., flight*drag))/np.maximum(drag, 1.e-6)
    depth = p[:, 1]+v[:, 1]*time
    lateral = p[:, 0]+v[:, 0]*time
    penalty = (np.abs(depth-.65)+.45*np.abs(lateral)+.5*np.maximum(0., 3.4-v[:, 1])
               +.5*np.maximum(0., 1.9-v[:, 2]))
    return np.where(out['legal'], -.5+.05*np.minimum(4., np.nan_to_num(penalty, nan=4.)),
                    np.where((dep[:, 1] == 1) & np.isfinite(penalty), np.minimum(6., penalty), 8.))


def sample(rng, center, covariance, best):
    half = rng.multivariate_normal(np.zeros(10), covariance, size=BATCH//2)
    z = (center+np.vstack([half, -half])).clip(-3., 3.)
    z[0] = best
    return z


def update(z, scores, covariance):
    elite = z[np.argsort(scores, kind='stable')[:7]]
    center = elite.mean(0)
    return center, .25*covariance+.75*np.cov(elite.T)+.025*np.eye(10)


def grade(t, env, cut, u):
    long, sim, arena = env
    advance = engine.native.advance
    with patch.object(advance, 'LEAD', fork.H-32):
        out, _ = advance.extended(arena, sim, cut, False, u)
        awards = np.zeros((len(u), 3), bool)
        awards[:, 0] = out['legal']
        idx = np.flatnonzero(out['legal'])
        if len(idx):
            for j, dz in enumerate((-.001, .001), 1):
                shifted = t.A.shifted(arena, cut, dz)
                alt, _ = advance.extended(arena, sim, shifted, False, u[idx])
                awards[idx, j] = alt['legal']
    return awards, out


def search(run, generate_u, uid):
    rng = np.random.default_rng([883, uid])
    center, covariance = np.zeros(10), np.eye(10)
    best = center.copy()
    minimum, stable_count, rounds = None, 0, []
    seen = set()
    for _ in range(6):
        z = sample(rng, center, covariance, best)
        u = generate_u(z)
        if not rounds:
            baseline = u[0].copy()
        awards, out = run(u)
        distance = np.mean(np.abs(u-baseline), axis=(1, 2))
        stable = awards.all(axis=1)
        scores = np.where(stable, -2.+distance, np.where(awards[:, 0], -1.+distance/2.,
                                                           objective(out)+.05*distance))
        for i in np.flatnonzero(stable):
            seen.add(u[i].tobytes())
        stable_count = len(seen)
        j = int(np.argmin(scores))
        if minimum is None or scores[j] < minimum:
            best, minimum = z[j].copy(), scores[j]
        rounds.append(dict(z=z.tolist(), scores=scores.tolist(), awards=awards.tolist()))
        if stable_count >= 2:
            break
        center, covariance = update(z, scores, covariance)
    return best, rounds


def verify(t, env, cut, u):
    def actors(idx):
        return [lambda j, q, ref, i=i: u[i, j] for i in idx]
    out, sent, q, steps = fork.evaluate(*env, cut, actors(range(len(u))))
    for i, n in enumerate(steps):
        np.testing.assert_array_equal(sent[i, :n], u[i, :n])
    awards = np.zeros((len(u), 3), bool)
    awards[:, 0] = out['legal']
    idx = np.flatnonzero(out['legal'])
    if len(idx):
        for j, dz in enumerate((-.001, .001), 1):
            changed = t.A.shifted(env[2], cut, dz)
            alt, *_ = fork.evaluate(*env, changed, actors(idx))
            awards[idx, j] = alt['legal']
    return dict(awards=awards.tolist(), side=awards[:, 0].astype(int).tolist(),
                steps=steps, q=q.tolist(), u=u.tolist(),
                exits=[v[2:5].tolist() if v[1]==1 else None for v in out['exit']])


class Bank:
    def __init__(self, files, limits):
        files.update((Path(__file__), Path(source.__file__)))
        self.limits = limits


def exercise(t, env, cut, key, tape, model, info, p):
    def commands(z):
        return generate(cut.args[3], tape, 60*key[2], z, model.limits)
    with source.response(env[2], env[1], source.LEVELS['medium']):
        best, rounds = search(lambda u: grade(t, env, cut, u), commands, info['id'])
        check = verify(t, env, cut, commands(np.stack((np.zeros(10), best))))
    assert check['awards'][0] == rounds[0]['awards'][0]
    assert any(best.tolist() == z and check['awards'][1] == a
               for r in rounds for z, a in zip(r['z'], r['awards'], strict=True))
    return dict(**info, **check, rounds=rounds, best=best.tolist(), ref=cut.args[3][:5].tolist())


def run(slot):
    original = job.decisions

    def openings(*args):
        for item in original(*args):
            if item[-2]['leg'] == 0:
                yield item

    with (patch.multiple(job, ROOT=ROOT, exercise=exercise, decisions=openings),
          patch.object(job.bridge, 'Bank', Bank)):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))
